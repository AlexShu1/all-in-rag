# 锁车交易链路实测

《瓜子出海实战 3 锁车交易与订单一致性（经得住追问版）》脑图和同名的《详细设计文档》（都在 `notes/project/`）里的
数字来自本目录的 `lock_order_probe.py`：在本机 MySQL 26.7.0 的临时实例上验证并发锁车、幂等下单、状态机守卫、
本地消息表和缓存旁路。E8 的缓存用进程内 dict 模拟，验证的是操作交错的时序，不代表 Redis 本身的行为。

## 实验 vs 结论

| 编号 | 验证的性质 | 实测结果（results.log） |
|---|---|---|
| E1 | 先查后改的竞态 | 两个连接都读到在售后各自更新，都以为锁车成功；50 个并发时 50 人被告知成功 |
| E2 | 条件更新 | `UPDATE … WHERE 状态=在售` 先到的影响 1 行、后到 0 行；50 个并发恰好 1 人成功 |
| E3 | 行锁 | `FOR UPDATE NOWAIT` 立刻失败（错误号 3572）；普通 `FOR UPDATE` 阻塞 1.00 秒后读到最新已提交状态 |
| E4 | 迟到释放与令牌 | 不带令牌的释放影响 1 行，误解了别人的锁；带令牌影响 0 行 |
| E5 | 幂等下单 | 同一请求号重复提交被唯一索引拦下（错误号 1062），订单只有 1 条 |
| E6 | 状态机守卫 | 重复的支付回调、取消后才到的支付成功都被拦下；只写条件更新不查状态机，非法迁移照样成功 |
| E7 | 本地消息表 | 提交前抛异常：订单、事件、车辆状态一起回滚；消息重复投递第二次被跳过 |
| E8 | 缓存旁路 | 先删缓存再更新库：缓存 100 对库 200；先更新库再删缓存的窄窗口：缓存 300 对库 400 |
| E9 | 对账 | 反连接查询找出已售但没有事件的车，补偿 1 条后剩余 0 条 |

## 复现

```bash
# 1. 起一个隔离的临时实例，只走 unix socket，不碰常驻服务
mkdir -p /tmp/trade_exp
mysqld --no-defaults --initialize-insecure --datadir=/tmp/trade_exp/data --log-error=/tmp/trade_exp/init.err
mysqld --no-defaults --datadir=/tmp/trade_exp/data --socket=/tmp/trade_exp/mysql.sock \
  --pid-file=/tmp/trade_exp/mysqld.pid --skip-networking --mysqlx=OFF \
  --innodb-buffer-pool-chunk-size=1M --daemonize --log-error=/tmp/trade_exp/mysqld.err

# 2. 跑实验（pymysql 不在 conda 环境里，脚本从 /tmp/mysql_exp/pylib 加载；没有就先 pip install pymysql）
~/miniconda3/envs/all-in-rag/bin/python -I lock_order_probe.py > results.log

# 3. 用完关掉并清理（数据目录约 300MB）
mysqladmin --no-defaults -S /tmp/trade_exp/mysql.sock -uroot shutdown && rm -rf /tmp/trade_exp/data
```

改参数玩：`BUYERS_PER_CAR` 调并发数；`ALLOWED_TRANSITIONS` 增删迁移看 E6 的拒绝情况；
E8 里把读写顺序对调，观察缓存脏窗口怎么变。结论标注的是 26.7.0 的行为，线上版本不同要复测。
