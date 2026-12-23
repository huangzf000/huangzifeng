# 医疗大模型研究组 · 新人中期挑战

**Zifeng Huang** · [AI 协作记录](./AI_Chat_Records.md)

本仓库展示如何从病例文本中提取医学实体，以及如何用基线临床指标预测心衰患者在随访期间的死亡事件。第三个任务将两个项目中的开发和排错经验整理成面向医学新生的图文指南。

## 目录与成果

| 目录 | 任务 | 源文件与数据 | 直接查看 |
| --- | --- | --- | --- |
| [TASK1](./TASK1/) | 中文病例实体抽取 | [病例 PDF](./TASK1/A%20case%20of%20portal%20vein%20recanalization%20and%20symptomatic%20heart%20failure.pdf) · [抽取脚本](./TASK1/extract_entities.py) | [结构化结果 JSON](./TASK1/result.json) |
| [TASK2](./TASK2/) | 心衰预测与英文论文 | [临床数据 CSV](./TASK2/heart_failure_clinical_records_dataset.csv) · [分析脚本](./TASK2/analysis.py) · [LaTeX 源码与配图](./TASK2/TASK2-LaTeX.zip) | [英文论文 PDF](./TASK2/导出论文·.pdf) |
| [TASK3](./TASK3/) | 医疗大模型新人快速上手指南 | [Markdown 源文档](./TASK3/医疗大模型新人快速上手指南.md) | [图文指南 PDF](./TASK3/医疗大模型新人快速上手指南.pdf) |

通过上表可以直接阅读结果，无需安装 Python 或提供 API 密钥。以下命令用于复现分析。

## 准备运行环境

下载并解压仓库，在能看到 `TASK1`、`TASK2` 和 `TASK3` 的根目录打开 Windows PowerShell。建议在副本中运行，避免覆盖已保存的结果。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r .\TASK1\requirements.txt -r .\TASK2\requirements.txt
```

下文直接调用虚拟环境中的 Python，无需手动激活。只复现一个任务时，可以只安装对应的 [TASK1 依赖](./TASK1/requirements.txt) 或 [TASK2 依赖](./TASK2/requirements.txt)。

## TASK1 · 从病例 PDF 到 JSON

脚本从指定 PDF 读取文本，调用兼容 Chat Completions 的模型接口，校验返回的 JSON。五类字段分别为患者基本信息 `patient`、症状 `symptoms`、既往史 `medical_history`、诊断 `diagnoses` 和治疗 `treatments`。

**第一步，离线预览。** 保持原始 PDF 的文件名和位置不变，运行后打开 `TASK1/case_preview.txt` 核对文本。

```powershell
.\.venv\Scripts\python.exe .\TASK1\extract_entities.py --preview
```

**第二步，按需联网。** 先核对脚本顶部的 `API_URL` 和 `MODEL`。当前配置指向第三方服务 `aitechflux.com`，模型标识为 `gpt-6.2-sol`。脚本优先读取环境变量 `AITECHFLUX_API_KEY`，未设置时会在终端提示隐藏输入。请勿把密钥写入代码或提交到仓库。

以下两条命令都会发起请求，可能产生费用。第一条只测试连接。第二条会将提取的病例文本发送至配置的服务，校验通过后覆盖 `TASK1/result.json`。只处理获准发送的材料。

```powershell
# 连接测试
.\.venv\Scripts\python.exe .\TASK1\extract_entities.py

# 正式抽取，超时参数以秒为单位
.\.venv\Scripts\python.exe .\TASK1\extract_entities.py --extract --timeout 180
```

复核时请对照原文检查否定表述、疑似诊断和治疗时序。字段校验通过后，医学内容仍需人工核对。

## TASK2 · 心衰预测与英文论文

### 运行分析

```powershell
.\.venv\Scripts\python.exe .\TASK2\analysis.py
```

脚本读取同目录的 [Heart Failure Clinical Records 数据集](https://doi.org/10.24432/C5Z89R)，检查缺失、重复和极端值。以 `DEATH_EVENT = 1` 为正类，排除结局列和入组时未知的随访时长 `time`，保留 11 个基线特征。按结局分层划分 239 条训练记录和 60 条测试记录，随机种子为 42。

逻辑回归使用训练集估计的均值和标准差进行标准化。随机森林使用原始量纲，包含 300 棵树。两个模型在同一测试集上评估，分类阈值为 0.50，AUC 由连续预测分数计算。

| 模型 | Accuracy | Precision | Recall | F1 | ROC AUC |
| --- | ---: | ---: | ---: | ---: | ---: |
| 逻辑回归 | 0.7000 | 0.5385 | 0.3684 | 0.4375 | 0.7445 |
| 随机森林 | 0.7500 | 0.6429 | 0.4737 | 0.5455 | 0.7953 |

测试集共记录 19 例死亡。逻辑回归识别出 7 例，随机森林识别出 9 例。结果来自一次内部划分，且每位患者的随访长度不同。示例概率仅供课程演示，不能解释为一年内的死亡风险。

运行后在 `TASK2/` 查看两份结果表和三张图。终端还会打印排名前三的特征、分组中位数和虚拟患者的预测概率。

| 文件 | 内容 |
| --- | --- |
| `metrics.csv`、`roc_curve.pdf` | 模型评估指标与 ROC 曲线 |
| `feature_importance.csv`、`feature_importance.pdf` | 随机森林特征排名与条形图 |
| `correlation_heatmap.pdf` | 训练集 Spearman 相关性热力图 |

### 编译论文

[论文源码包](./TASK2/TASK2-LaTeX.zip) 包含 `main.tex`、`references.bib`、三张统计图及单独制作的 AI 辅助流程图 `heart_failure_workflow.pdf`。四张图与源文件同级，使用包内文件即可编译。

安装 Tectonic 后，从仓库根目录执行以下命令。首次编译可能需要联网下载 LaTeX 资源。

```powershell
Expand-Archive -LiteralPath .\TASK2\TASK2-LaTeX.zip -DestinationPath .\TASK2\paper
Push-Location .\TASK2\paper
tectonic main.tex
Pop-Location
```

输出文件为 `TASK2/paper/main.pdf`。已解压时跳过第一条命令。若要使用重新分析生成的统计图，先将三张同名 PDF 复制到 `paper` 目录，再编译。

## TASK3 · 新人快速上手指南

指南从 Python 环境配置和 API 调用讲起，提供按现象排查错误的提示词、离线练习和科研绘图核对示例。可以[在线阅读 Markdown](./TASK3/医疗大模型新人快速上手指南.md) 或[查看 PDF](./TASK3/医疗大模型新人快速上手指南.pdf)。

离线阅读 Markdown 时，请将 `importance_check.png`、`roc_check.png`、`workflow_check.png` 与源文档保存在同一目录。
