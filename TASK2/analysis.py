from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score,
    roc_auc_score, roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

task_dir = Path(__file__).resolve().parent
csv_path = task_dir / "heart_failure_clinical_records_dataset.csv"
df = pd.read_csv(csv_path)

print("数据形状：", df.shape)
print("\n各列数据类型：\n", df.dtypes)
print("\n各列缺失值：\n", df.isna().sum())
print("\n完全重复的行数：", df.duplicated().sum())
print("\n结局计数：\n", df["DEATH_EVENT"].value_counts().sort_index())
print("\n描述性统计：\n", df.describe().T)

continuous = [
    "age", "creatinine_phosphokinase", "ejection_fraction", "platelets",
    "serum_creatinine", "serum_sodium", "time",
]

if df.isna().any().any():
    raise ValueError("发现缺失值，请先检查数据来源。")
print("\n无缺失值，无需填补。")

binary = [
    "anaemia", "diabetes", "high_blood_pressure",
    "sex", "smoking", "DEATH_EVENT",
]
if not df[binary].isin([0, 1]).all().all():
    raise ValueError("发现二元字段的取值不在 0 和 1 中。")

values = df[continuous]
if values.le(0).any().any() or df["ejection_fraction"].gt(100).any():
    raise ValueError("有数值超出基本范围，请核对原始记录和单位。")

q1 = values.quantile(0.25)
q3 = values.quantile(0.75)
iqr = q3 - q1
flags = values.lt(q1 - 1.5 * iqr) | values.gt(q3 + 1.5 * iqr)
print("\n各列 IQR 标记数：\n", flags.sum())
print("IQR 标记用于观察极端值，本次分析保留全部记录。")
X = df.drop(columns=["DEATH_EVENT", "time"])
y = df["DEATH_EVENT"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)
print("\n训练集：", X_train.shape, "测试集：", X_test.shape)
print("测试集结局计数：\n", y_test.value_counts().sort_index())

corr = X_train.assign(DEATH_EVENT=y_train).corr(method="spearman")
fig, ax = plt.subplots(figsize=(11, 8), layout="constrained")
sns.heatmap(
    corr, center=0, vmin=-1, vmax=1, cmap="vlag",
    annot=True, fmt=".2f", annot_kws={"size": 8}, ax=ax,
)
ax.tick_params(axis="x", labelrotation=55)
ax.tick_params(axis="y", labelrotation=0)
ax.set_title("Spearman correlations in the training set")
fig.savefig(task_dir / "correlation_heatmap.pdf")
plt.close(fig)

# 年龄和血小板计数等指标的单位和数值范围不同。逻辑回归先做标准化，使正则化对系数的惩罚具有可比性。
# Pipeline 只用训练集计算均值和标准差，再用这组参数转换测试集和新患者的数据。
# 随机森林按特征值的大小顺序划分样本。标准化保留这个顺序，因此随机森林直接使用原始数值。
models = {
    "Logistic Regression": make_pipeline(
        StandardScaler(), LogisticRegression(max_iter=1000)
    ),
    "Random Forest": RandomForestClassifier(
        n_estimators=300, random_state=42
    ),
}
styles = [("#0072B2", "-"), ("#D55E00", "--")]
rows = []
fig, ax = plt.subplots(figsize=(5.5, 5.0), layout="constrained")

for (name, model), (color, line_style) in zip(models.items(), styles):
    model.fit(X_train, y_train)
    death_col = list(model.classes_).index(1)
    probability = model.predict_proba(X_test)[:, death_col]
    predicted = (probability >= 0.5).astype(int)
    auc = roc_auc_score(y_test, probability)

    rows.append({
        "model": name,
        "accuracy": accuracy_score(y_test, predicted),
        "precision": precision_score(y_test, predicted, zero_division=0),
        "recall": recall_score(y_test, predicted, zero_division=0),
        "f1": f1_score(y_test, predicted, zero_division=0),
        "auc": auc,
    })
    fpr, tpr, _ = roc_curve(y_test, probability, pos_label=1)
    ax.plot(
        fpr, tpr, color=color, linestyle=line_style,
        label=f"{name} (AUC = {auc:.3f})",
    )

metrics = pd.DataFrame(rows)
print("\n测试集评估：\n", metrics.round(3).to_string(index=False))
metrics.to_csv(task_dir / "metrics.csv", index=False)

ax.plot([0, 1], [0, 1], color="0.5", linestyle=":", label="Chance")
ax.set(
    xlim=(0, 1), ylim=(0, 1),
    xlabel="False positive rate", ylabel="True positive rate",
    title="ROC curves on the test set",
)
ax.legend(loc="lower right")
fig.savefig(task_dir / "roc_curve.pdf")
plt.close(fig)
forest = models["Random Forest"]
importance = pd.Series(forest.feature_importances_, index=X_train.columns)
importance = importance.sort_values(ascending=False).rename("importance")
importance.to_csv(task_dir / "feature_importance.csv", index_label="feature")

top3 = importance.head(3)
print("\n随机森林重要性前三名：\n", top3)
group_medians = X_train[top3.index].groupby(y_train).median()
print("\n前三项的训练集分组中位数：\n", group_medians)

# 用训练集的实际中位数说明方向，再结合指标的临床含义解释。
clinical_context = {
    "serum_creatinine": (
        "血清肌酐", " mg/dL",
        "血清肌酐用于评估肾功能，较高水平可能提示肾功能受损。",
    ),
    "ejection_fraction": (
        "射血分数", "%",
        "射血分数描述左心室每次收缩射出的血量比例，较低数值提示收缩泵血功能较弱。",
    ),
    "creatinine_phosphokinase": (
        "肌酸激酶（CPK）", " µg/L",
        "血中 CPK 升高可与组织损伤有关，来源可包括骨骼肌等多种组织。",
    ),
    "age": (
        "年龄", " 岁",
        "年龄是心衰预后研究常用的人口学变量。",
    ),
}
print("\n前三项预测因子的医学初步解释（训练集）：")
for rank, (feature, score) in enumerate(top3.items(), start=1):
    label, unit, note = clinical_context.get(
        feature, (feature, "", "可结合分组结果和相关临床文献解释。")
    )
    without_event = group_medians.loc[0, feature]
    with_event = group_medians.loc[1, feature]
    print(f"{rank}. {label}（重要性 {score:.3f}）")
    print(f"   未记录死亡组中位数 {without_event:g}{unit}，死亡组 {with_event:g}{unit}。")
    print(f"   {note}")
print("这些结果描述本次模型的预测贡献和样本中的组间差异，因果关系需另行验证。")

fig, ax = plt.subplots(figsize=(7, 4.8), layout="constrained")
importance.sort_values().plot.barh(ax=ax, color="#0072B2")
ax.set(
    xlabel="Mean decrease in impurity",
    title="Random Forest feature importance"
)
fig.savefig(task_dir / "feature_importance.pdf")
plt.close(fig)
new_patient = pd.DataFrame([{
    "age": 70,
    "anaemia": 1,
    "creatinine_phosphokinase": 180,
    "diabetes": 0,
    "ejection_fraction": 30,
    "high_blood_pressure": 1,
    "platelets": 240000,
    "serum_creatinine": 1.5,
    "serum_sodium": 136,
    "sex": 1,
    "smoking": 0,
}])[X.columns]

print("\n虚拟患者示例：")
for name, model in models.items():
    death_col = list(model.classes_).index(1)
    probability = model.predict_proba(new_patient)[0, death_col]
    print(f"{name} 估计的死亡事件概率：{probability:.1%}")
