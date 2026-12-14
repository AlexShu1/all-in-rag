"""锁车交易链路实测：并发锁车、幂等下单、状态机守卫、本地消息表、缓存旁路。

在本机 /tmp 下的独立临时实例上运行，只走 unix socket；E8 的缓存用进程内 dict 模拟，
验证的是操作交错的时序，不代表 Redis 本身的行为。
"""
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

# pymysql 不在 conda 环境里，沿用之前实验装在 /tmp 的那份
sys.path.insert(0, "/tmp/mysql_exp/pylib")
import pymysql  # noqa: E402

SOCKET = "/tmp/trade_exp/mysql.sock"
DB = "trade_exp"
BUYERS_PER_CAR = 50
ALLOWED_TRANSITIONS = {
    "LOCKED": {"PAID", "CANCELLED"},
    "PAID": {"SHIPPED"},
    "SHIPPED": {"DELIVERED"},
    "CANCELLED": {"REFUNDED"},
}
SOLD_WITHOUT_EVENT_SQL = """
    SELECT s.car_id FROM car_stock s
    LEFT JOIN outbox_event o ON o.aggregate_id = s.car_id AND o.event_type = 'CAR_SOLD'
    WHERE s.status = 2 AND o.event_id IS NULL
    ORDER BY s.car_id"""


def conn(autocommit=True):
    return pymysql.connect(unix_socket=SOCKET, user="root", database=DB, autocommit=autocommit)


def q(c, sql, args=None):
    with c.cursor() as cur:
        cur.execute(sql, args)
        return cur.fetchall()


def exec_update(c, sql, args=None):
    with c.cursor() as cur:
        cur.execute(sql, args)
        return cur.rowcount


def reset_car(car_id, status=0):
    c = conn()
    exec_update(c, "DELETE FROM car_stock WHERE car_id = %s", (car_id,))
    exec_update(c, "INSERT INTO car_stock (car_id, status) VALUES (%s, %s)", (car_id, status))
    c.close()


def setup_schema():
    admin = pymysql.connect(unix_socket=SOCKET, user="root", autocommit=True)
    exec_update(admin, "DROP DATABASE IF EXISTS " + DB)
    exec_update(admin, "CREATE DATABASE " + DB)
    c = conn()
    for ddl in (
        """CREATE TABLE car_stock (
             car_id       INT PRIMARY KEY,
             status       TINYINT NOT NULL DEFAULT 0 COMMENT '0在售 1锁车 2已售',
             lock_token   VARCHAR(40) NULL,
             lock_buyer   INT NULL,
             locked_until DATETIME NULL,
             price_minor  BIGINT NOT NULL DEFAULT 100
           ) ENGINE=InnoDB""",
        """CREATE TABLE car_order (
             order_id     BIGINT AUTO_INCREMENT PRIMARY KEY,
             buyer_id     INT NOT NULL,
             car_id       INT NOT NULL,
             request_id   VARCHAR(40) NOT NULL,
             status       VARCHAR(16) NOT NULL,
             amount_minor BIGINT NOT NULL,
             created_at   DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
             UNIQUE KEY uk_buyer_request (buyer_id, request_id)
           ) ENGINE=InnoDB""",
        """CREATE TABLE outbox_event (
             event_id     VARCHAR(40) PRIMARY KEY,
             aggregate_id BIGINT NOT NULL,
             event_type   VARCHAR(40) NOT NULL,
             payload      VARCHAR(200) NOT NULL,
             status       VARCHAR(10) NOT NULL DEFAULT 'NEW'
           ) ENGINE=InnoDB""",
        """CREATE TABLE consumed_event (
             event_id    VARCHAR(40) PRIMARY KEY,
             consumed_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP
           ) ENGINE=InnoDB""",
    ):
        exec_update(c, ddl)
    c.close()
    admin.close()


def lock_car(c, car_id, buyer, token):
    return exec_update(
        c,
        "UPDATE car_stock SET status = 1, lock_buyer = %s, lock_token = %s "
        "WHERE car_id = %s AND status = 0",
        (buyer, token, car_id),
    )


def e1_unprotected_check_then_act():
    reset_car(1)
    a, b = conn(), conn()
    seen_a = q(a, "SELECT status FROM car_stock WHERE car_id = 1")[0][0]
    seen_b = q(b, "SELECT status FROM car_stock WHERE car_id = 1")[0][0]
    exec_update(a, "UPDATE car_stock SET status = 1, lock_buyer = 101 WHERE car_id = 1")
    exec_update(b, "UPDATE car_stock SET status = 1, lock_buyer = 102 WHERE car_id = 1")
    status, buyer = q(conn(), "SELECT status, lock_buyer FROM car_stock WHERE car_id = 1")[0]
    print(f"[E1] A 读到 status={seen_a}，B 读到 status={seen_b}，随后各自 UPDATE 且不带状态条件")
    print(f"     A、B 都以为锁车成功；表里 status={status} lock_buyer={buyer}，B 覆盖了 A")


def e1b_concurrent_unprotected():
    reset_car(2)
    barrier = threading.Barrier(BUYERS_PER_CAR)
    success = []

    def try_lock(buyer):
        c = conn()
        status = q(c, "SELECT status FROM car_stock WHERE car_id = 2")[0][0]
        # 等所有连接都读完再一起写，竞态稳定复现而不是靠运气
        barrier.wait(timeout=10)
        affected = exec_update(c, "UPDATE car_stock SET status = 1, lock_buyer = %s WHERE car_id = 2", (buyer,))
        if status == 0 and affected == 1:
            success.append(buyer)
        c.close()

    with ThreadPoolExecutor(max_workers=BUYERS_PER_CAR) as pool:
        list(pool.map(try_lock, range(1000, 1000 + BUYERS_PER_CAR)))
    print(f"[E1b] {BUYERS_PER_CAR} 个买家并发先查后改：{len(success)} 人被告知锁车成功")


def e2_conditional_update():
    reset_car(3)
    a, b = conn(), conn()
    first = lock_car(a, 3, 201, "T1")
    second = lock_car(b, 3, 202, "T2")
    print(f"[E2] 条件更新 ... WHERE car_id = 3 AND status = 0：先到的 A 影响 {first} 行，后到的 B 影响 {second} 行")


def e2b_concurrent_conditional():
    reset_car(4)
    barrier = threading.Barrier(BUYERS_PER_CAR)
    success = []

    def try_lock(buyer):
        c = conn()
        barrier.wait(timeout=10)
        if lock_car(c, 4, buyer, f"T{buyer}") == 1:
            success.append(buyer)
        c.close()

    with ThreadPoolExecutor(max_workers=BUYERS_PER_CAR) as pool:
        list(pool.map(try_lock, range(2000, 2000 + BUYERS_PER_CAR)))
    print(f"[E2b] {BUYERS_PER_CAR} 个买家并发条件更新：{len(success)} 人成功")


def e3_pessimistic_row_lock():
    reset_car(5)
    a = conn(autocommit=False)
    q(a, "SELECT status FROM car_stock WHERE car_id = 5 FOR UPDATE")
    b = conn(autocommit=False)
    try:
        q(b, "SELECT status FROM car_stock WHERE car_id = 5 FOR UPDATE NOWAIT")
    except pymysql.err.OperationalError as e:
        print(f"[E3] B 用 FOR UPDATE NOWAIT：立刻失败 errno={e.args[0]}，{e.args[1]}")
    b.rollback()
    b.close()

    exec_update(a, "UPDATE car_stock SET status = 1, lock_buyer = 301 WHERE car_id = 5")
    result = {}

    def blocking_select():
        c = conn(autocommit=False)
        started = time.time()
        result["status"] = q(c, "SELECT status FROM car_stock WHERE car_id = 5 FOR UPDATE")[0][0]
        result["waited"] = time.time() - started
        c.rollback()
        c.close()

    worker = threading.Thread(target=blocking_select)
    worker.start()
    time.sleep(1.0)
    a.commit()
    worker.join()
    a.close()
    print(f"     A 提交前 B 的普通 FOR UPDATE 阻塞 {result['waited']:.2f}s，拿到锁后读到 status={result['status']}")
    print("     锁车要用当前读：B 拿到行锁时 A 已提交，读到的是最新状态而不是快照")


def e4_late_release_needs_token():
    reset_car(6)
    c = conn()
    lock_car(c, 6, 401, "T1")
    exec_update(c, "UPDATE car_stock SET locked_until = NOW() - INTERVAL 30 MINUTE WHERE car_id = 6")
    expired = exec_update(
        c,
        "UPDATE car_stock SET status = 0, lock_token = NULL, lock_buyer = NULL "
        "WHERE car_id = 6 AND lock_token = 'T1' AND locked_until < NOW()",
    )
    second = lock_car(c, 6, 402, "T2")
    naive = exec_update(c, "UPDATE car_stock SET status = 0, lock_token = NULL, lock_buyer = NULL WHERE car_id = 6")
    print(f"[E4] 超时释放 {expired} 行，B 重新锁车 {second} 行")
    print(f"     A 的释放请求迟到且不带令牌：影响 {naive} 行，B 的锁被误解掉了")

    lock_car(c, 6, 402, "T2")
    fenced = exec_update(
        c,
        "UPDATE car_stock SET status = 0, lock_token = NULL, lock_buyer = NULL "
        "WHERE car_id = 6 AND lock_token = 'T1'",
    )
    _, buyer = q(c, "SELECT status, lock_buyer FROM car_stock WHERE car_id = 6")[0]
    print(f"     A 的释放请求带令牌 ... AND lock_token = 'T1'：影响 {fenced} 行，B（buyer={buyer}）的锁保住")


def e5_idempotent_order():
    c = conn()
    exec_update(c, "DELETE FROM car_order WHERE buyer_id = 501")
    insert = (
        "INSERT INTO car_order (buyer_id, car_id, request_id, status, amount_minor) "
        "VALUES (501, 1, 'req-501', 'LOCKED', 1230000)"
    )
    first = exec_update(c, insert)
    try:
        exec_update(c, insert)
    except pymysql.err.IntegrityError as e:
        print(f"[E5] 首次提交 {first} 行；同一 request_id 重试被唯一索引拦下 errno={e.args[0]}")
    orders = q(c, "SELECT order_id, status FROM car_order WHERE buyer_id = 501 AND request_id = 'req-501'")
    print(f"     订单表只有 {len(orders)} 条 {orders[0]}，重试的客户端拿回同一单")


def e6_state_machine_guard():
    c = conn()
    exec_update(c, "DELETE FROM car_order WHERE buyer_id IN (502, 503)")
    exec_update(
        c,
        "INSERT INTO car_order (buyer_id, car_id, request_id, status, amount_minor) "
        "VALUES (502, 1, 'r502', 'LOCKED', 1), (503, 2, 'r503', 'LOCKED', 1)",
    )
    order_a, order_b = (row[0] for row in q(c, "SELECT order_id FROM car_order WHERE buyer_id IN (502, 503) ORDER BY order_id"))

    def move(order_id, src, dst):
        if dst not in ALLOWED_TRANSITIONS.get(src, ()):
            return "拒绝：不在状态机定义里"
        sql = "UPDATE car_order SET status = %s WHERE order_id = %s AND status = %s"
        return f"{exec_update(c, sql, (dst, order_id, src))} 行"

    print("[E6] 迁移 = 状态机定义判合法 + 条件更新防过期写，两层各拦一类错误")
    print(f"     LOCKED→PAID 首次：{move(order_a, 'LOCKED', 'PAID')}")
    print(f"     LOCKED→PAID 第二次（支付回调重复）：{move(order_a, 'LOCKED', 'PAID')}，条件更新拦住")
    print(f"     PAID→SHIPPED：{move(order_a, 'PAID', 'SHIPPED')}")
    print(f"     SHIPPED→PAID：{move(order_a, 'SHIPPED', 'PAID')}")
    print(f"     LOCKED→CANCELLED：{move(order_b, 'LOCKED', 'CANCELLED')}")
    print(f"     CANCELLED→PAID（取消后支付成功才到）：{move(order_b, 'CANCELLED', 'PAID')}，转退款分支")
    raw = exec_update(
        c, "UPDATE car_order SET status = 'PAID' WHERE order_id = %s AND status = 'SHIPPED'", (order_a,)
    )
    print(f"     只写条件更新不查状态机：SHIPPED→PAID 照样影响 {raw} 行，合法性只能靠状态机定义")


def e7_outbox_same_transaction():
    c = conn()
    exec_update(c, "DELETE FROM consumed_event")
    exec_update(c, "DELETE FROM outbox_event WHERE event_id = 'evt-601'")
    exec_update(c, "DELETE FROM car_order WHERE buyer_id = 601")
    reset_car(7, status=1)
    exec_update(c, "UPDATE car_stock SET lock_token = 'T601', lock_buyer = 601 WHERE car_id = 7")

    def place_order(fail_after_writes):
        txn = conn(autocommit=False)
        try:
            exec_update(txn, "UPDATE car_stock SET status = 2 WHERE car_id = 7 AND status = 1 AND lock_token = 'T601'")
            exec_update(
                txn,
                "INSERT INTO car_order (buyer_id, car_id, request_id, status, amount_minor) "
                "VALUES (601, 7, 'r601', 'PAID', 1230000)",
            )
            exec_update(
                txn,
                "INSERT INTO outbox_event (event_id, aggregate_id, event_type, payload) "
                "VALUES ('evt-601', 7, 'CAR_SOLD', '{\"order\": 601}')",
            )
            if fail_after_writes:
                raise RuntimeError("提交前抛异常")
            txn.commit()
        except RuntimeError:
            txn.rollback()
        finally:
            txn.close()

    def count_writes():
        stock = q(c, "SELECT status FROM car_stock WHERE car_id = 7")[0][0]
        orders = q(c, "SELECT COUNT(*) FROM car_order WHERE buyer_id = 601")[0][0]
        events = q(c, "SELECT COUNT(*) FROM outbox_event WHERE event_id = 'evt-601'")[0][0]
        return f"车辆 status={stock}，订单 {orders} 条，事件 {events} 条"

    place_order(fail_after_writes=True)
    print(f"[E7] 订单、事件、车辆状态同事务，提交前抛异常回滚后：{count_writes()}")
    place_order(fail_after_writes=False)
    print(f"     重跑并提交后：{count_writes()}")

    def consume(event_id):
        try:
            exec_update(c, "INSERT INTO consumed_event (event_id) VALUES (%s)", (event_id,))
        except pymysql.err.IntegrityError:
            return "跳过"
        return "执行业务"

    print(f"     消费者收到 evt-601 第一次：{consume('evt-601')}；消息重复投递再来一次：{consume('evt-601')}")


def e8_cache_aside_interleaving():
    reset_car(8)
    read_price = "SELECT price_minor FROM car_stock WHERE car_id = 8"
    write_price = "UPDATE car_stock SET price_minor = %s WHERE car_id = 8"

    a = conn(autocommit=False)

    def read_db():
        # 每次读都是一条新连接，对应线上一次独立的读请求
        b = conn(autocommit=False)
        try:
            return q(b, read_price)[0][0]
        finally:
            b.rollback()
            b.close()

    cache = {8: 100}
    cache.pop(8)
    stale = read_db()
    exec_update(a, write_price, (200,))
    a.commit()
    cache[8] = stale
    print(f"[E8] 先删缓存再更新库：B 在删除后读到旧值 {stale}，A 提交 200，B 才回填 → 缓存={cache[8]} 库=200")

    cache = {8: 200}
    exec_update(a, write_price, (300,))
    a.commit()
    cache.pop(8)
    cache[8] = read_db()
    print(f"     先更新库再删缓存（常见交错）：B 删除后读库 → 缓存={cache[8]} 库=300，一致")

    cache.pop(8)
    stale = read_db()
    exec_update(a, write_price, (400,))
    a.commit()
    cache.pop(8, None)
    cache[8] = stale
    print(f"     先更新库再删缓存的窄窗口：B 先读库得到 {stale}，A 更新并删除后才回填 → 缓存={cache[8]} 库=400")
    print("     窄窗口要读请求比写请求先开始却更晚回填，概率低但不为零，所以还要 TTL 兜底")
    a.close()


def e9_reconciliation():
    c = conn()
    # 模拟一次绕过事务直接改库的变更：车被标成已售却没有事件
    reset_car(9, status=2)
    missing = q(c, SOLD_WITHOUT_EVENT_SQL)
    print(f"[E9] 对账 SQL 找出已售但没有 CAR_SOLD 事件的车：{[row[0] for row in missing]}")
    repaired = exec_update(
        c,
        """
        INSERT INTO outbox_event (event_id, aggregate_id, event_type, payload)
        SELECT CONCAT('repair-', s.car_id), s.car_id, 'CAR_SOLD', '{}'
        FROM car_stock s
        WHERE s.status = 2 AND NOT EXISTS (
            SELECT 1 FROM outbox_event o WHERE o.aggregate_id = s.car_id AND o.event_type = 'CAR_SOLD')""",
    )
    print(f"     补偿任务插入 {repaired} 条修复事件，再对账剩余 {len(q(c, SOLD_WITHOUT_EVENT_SQL))} 条")


def main():
    setup_schema()
    c = conn()
    version = q(c, "SELECT VERSION()")[0][0]
    isolation = q(c, "SELECT @@transaction_isolation")[0][0]
    print(f"MySQL {version}，隔离级别 {isolation}，临时实例只走 unix socket")
    c.close()
    for step in (
        e1_unprotected_check_then_act,
        e1b_concurrent_unprotected,
        e2_conditional_update,
        e2b_concurrent_conditional,
        e3_pessimistic_row_lock,
        e4_late_release_needs_token,
        e5_idempotent_order,
        e6_state_machine_guard,
        e7_outbox_same_transaction,
        e8_cache_aside_interleaving,
        e9_reconciliation,
    ):
        step()


if __name__ == "__main__":
    main()
