import sys
import time
from collections import Counter
from unstructured.partition.pdf import partition_pdf

# 在实际应用中，针对 pdf 的处理，目前更多选用的是 PaddleOCR、MinerU 等模型或工具。

# unstructured 默认的 strategy="auto" 就是官方给的决策流程，
# 逻辑是：
#   先试 fast，页面上抽不到文字再对那页回退到 hi_res。所以一般直接用 auto，等价于“能省则省”。
#
# 手动指定的时机：
#
# 明知全是文字层、只要内容 → fast
# 明知全是扫描图、只要文字 → ocr_only
# 要结构化元素/表格/图片，或做 RAG 知识库 → hi_res（或 auto + infer_table_structure=True）
# PDF文件路径
pdf_path = "../../data/C2/pdf/rag.pdf"

# 解析策略，可通过命令行参数指定：fast / hi_res / ocr_only
#   python 01_unstructured_pdf_example.py fast
#   python 01_unstructured_pdf_example.py hi_res
#   python 01_unstructured_pdf_example.py ocr_only
strategy = sys.argv[1] if len(sys.argv) > 1 else "hi_res"

# PDF 渲染成图片的分辨率。hi_res 会用它做版面检测与 OCR（默认 200，中文小字建议 300）。
# 注意：unstructured 0.18.11 里 ocr_only 分支内部调用 convert_pdf_to_images() 时
# 没有透传该参数，固定为 200 dpi，所以本参数对 ocr_only 不生效。
pdf_image_dpi = int(sys.argv[2]) if len(sys.argv) > 2 else 300

# partition_pdf 是 PDF 专用函数，比 partition 多出 strategy、languages、
# hi_res_model_name、infer_table_structure、图像提取等 PDF 特有参数
start = time.time()
elements = partition_pdf(
    filename=pdf_path,
    strategy=strategy,
    languages=["chi_sim", "eng"],  # 文档语种，OCR 阶段据此选择识别模型
    pdf_image_dpi=pdf_image_dpi,
)
elapsed = time.time() - start

# 打印解析结果
print(f"strategy={strategy} 解析完成: {len(elements)} 个元素, "
      f"{sum(len(str(e)) for e in elements)} 字符, 耗时 {elapsed:.1f}s")

# 统计元素类型
types = Counter(e.category for e in elements)
print(f"元素类型: {dict(types)}")

# 全量结果写入文件，方便对比不同策略的输出差异
out_path = f"output_{strategy}.txt"
with open(out_path, "w", encoding="utf-8") as f:
    for i, element in enumerate(elements, 1):
        f.write(f"Element {i} ({element.category}):\n{element}\n{'=' * 60}\n")
print(f"完整结果已保存: {out_path}")

# 控制台只预览前几个元素，避免刷屏
print("\n前 5 个元素预览:")
for i, element in enumerate(elements[:5], 1):
    text = str(element)
    preview = text[:200] + "..." if len(text) > 200 else text
    print(f"--- Element {i} ({element.category}) ---")
    print(preview)
