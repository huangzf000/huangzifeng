import argparse
import json
import os
import re
import sys
import warnings
from getpass import GetPassWarning, getpass
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


API_URL = "https://aitechflux.com/v1/chat/completions"
MODEL = "gpt-6.2-sol"
TASK_DIR = Path(__file__).resolve().parent
PDF_NAME = "A case of portal vein recanalization and symptomatic heart failure.pdf"
LIST_FIELDS = ("symptoms", "medical_history", "diagnoses", "treatments")

PROMPT = """
从病例报告中抽取本例患者的医学实体。只返回一个 JSON 对象，省略 Markdown 和说明文字。
固定结构如下：
{
  "patient": {"age": null, "sex": null},
  "symptoms": [],
  "medical_history": [],
  "diagnoses": [],
  "treatments": []
}
age 填整数岁，sex 填“男”或“女”。缺失填 null。
其他四个字段是中文字符串数组，每条记录一个实体。缺失填 []。
symptoms 记录主诉和主要临床表现，保留原文中的时间。
medical_history 记录既往疾病、外院诊断和长期用药。
diagnoses 记录本次诊断和病例所述并发症，保留“考虑”等不确定表述。
treatments 仅记录本次确实实施的治疗，保留必要的细节和时序。
图注和讨论仅采用明确描述本例患者的事实。忽略其他病例、一般治疗建议、
仅计划或未实施的措施。忠实抽取原文并去重。
"""


def read_api_key():
    api_key = os.getenv("AITECHFLUX_API_KEY", "").strip()
    if api_key:
        return api_key

    terminal_hint = "请在 PyCharm 的「终端」(Alt+F12) 或 PowerShell 中运行脚本并输入 API Key。"
    if sys.stdin is None or not sys.stdin.isatty():
        raise RuntimeError(terminal_hint)

    with warnings.catch_warnings():
        warnings.simplefilter("error", GetPassWarning)
        try:
            api_key = getpass("粘贴中转站 API Key（输入时不显示）: ").strip()
        except (EOFError, GetPassWarning):
            raise RuntimeError(terminal_hint) from None
    if not api_key:
        raise RuntimeError("未输入 API Key。")
    return api_key


def call_gpt(api_key, messages, timeout=90):
    payload = {"model": MODEL, "messages": messages}
    request = Request(
        API_URL,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json", "Accept": "application/json"},
        method="POST",
    )
    request.add_unredirected_header("Authorization", f"Bearer {api_key}")

    try:
        with urlopen(request, timeout=timeout) as response:
            result = json.load(response)
    except HTTPError as error:
        try:
            detail = json.load(error)["error"]["message"]
        except (KeyError, TypeError, ValueError):
            detail = error.reason
        detail = str(detail).replace(api_key, "[已隐藏]")[:500]
        raise RuntimeError(f"中转站返回 HTTP {error.code}：{detail}") from None
    except (URLError, TimeoutError) as error:
        reason = error.reason if isinstance(error, URLError) else error
        if isinstance(reason, TimeoutError):
            raise RuntimeError(
                f"连接中转站超时（超时设置为 {timeout} 秒）。"
                "可以用 --timeout 180 延长等待时间后重试。"
            ) from None
        raise RuntimeError(f"连接中转站失败：{reason}") from None
    except (UnicodeError, json.JSONDecodeError):
        raise RuntimeError("中转站的 HTTP 响应不是有效的 JSON。") from None

    try:
        choice = result["choices"][0]
        content = choice["message"]["content"]
    except (IndexError, KeyError, TypeError):
        raise RuntimeError("响应缺少 Chat Completions 的消息内容。") from None
    if choice.get("finish_reason") not in (None, "stop"):
        raise RuntimeError(f"模型输出未正常结束：{choice['finish_reason']}")
    if not isinstance(content, str) or not content.strip():
        raise RuntimeError("模型回复为空。")
    return content.strip(), result.get("model") or "接口未返回模型名称"


def read_case():
    pdf_path = TASK_DIR / PDF_NAME
    if not pdf_path.is_file():
        raise RuntimeError(f"请将原始病例 PDF 放在脚本同一目录：{pdf_path}")

    try:
        from pypdf import PdfReader
    except ModuleNotFoundError:
        raise RuntimeError("请先运行 python -m pip install pypdf==7.3.1") from None

    pages = [page.extract_text().strip() for page in PdfReader(pdf_path).pages]
    if not any(pages):
        raise RuntimeError("PDF 没有可提取的文字，请检查文件。")
    text = "\n\n".join(
        f"[PDF 第 {i} 页]\n{page}" for i, page in enumerate(pages, 1)
    )
    return re.split(r"\n参\s*考\s*文\s*献\s*\n", text, maxsplit=1)[0].strip()


def parse_entities(content):
    fenced = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", content, re.IGNORECASE | re.DOTALL)
    try:
        data = json.loads(fenced.group(1) if fenced else content)
    except json.JSONDecodeError as error:
        raise RuntimeError(f"模型回复未能解析为 JSON：{error.msg}") from None

    if not isinstance(data, dict) or set(data) != {"patient", *LIST_FIELDS}:
        raise RuntimeError("模型回复的 JSON 顶层字段与 Prompt 约定不符。")
    patient = data["patient"]
    if not isinstance(patient, dict) or set(patient) != {"age", "sex"}:
        raise RuntimeError("patient 必须包含 age 和 sex。")
    if patient["age"] is not None and type(patient["age"]) is not int:
        raise RuntimeError("age 必须为整数或 null。")
    if patient["sex"] not in ("男", "女", None):
        raise RuntimeError("sex 必须为男、女或 null。")
    for field in LIST_FIELDS:
        items = data[field]
        if not isinstance(items, list) or not all(
            isinstance(item, str) and item.strip() for item in items
        ):
            raise RuntimeError(f"{field} 必须是由非空字符串组成的数组。")
    return data


def main():
    parser = argparse.ArgumentParser(description="调用中转站 GPT，测试接口或提取病例实体。")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--extract", action="store_true", help="提取病例并生成 result.json")
    modes.add_argument("--preview", action="store_true", help="预览 PDF 文本，离线运行")
    parser.add_argument("--timeout", type=int, default=90, help="网络超时秒数，默认 90")
    args = parser.parse_args()
    if args.timeout < 1:
        parser.error("--timeout 必须为大于 0 的整数")

    if args.preview:
        path = TASK_DIR / "case_preview.txt"
        path.write_text(read_case() + "\n", encoding="utf-8")
        print(f"已保存 {path}")
        return

    if args.extract:
        messages = [
            {"role": "system", "content": PROMPT},
            {"role": "user", "content": read_case()},
        ]
    else:
        messages = [{"role": "user", "content": "请只回复：连接成功"}]

    api_key = read_api_key()
    print(f"正在向中转站请求 {MODEL}，请稍候…", flush=True)
    content, reported_model = call_gpt(api_key, messages, timeout=args.timeout)
    print(f"请求模型：{MODEL}\n接口报告的模型：{reported_model}")
    if args.extract:
        path = TASK_DIR / "result.json"
        formatted = json.dumps(parse_entities(content), ensure_ascii=False, indent=2)
        path.write_text(formatted + "\n", encoding="utf-8")
        print(f"已保存 {path}")
    else:
        print(f"模型回复：{content}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, RuntimeError) as error:
        raise SystemExit(str(error)) from None
