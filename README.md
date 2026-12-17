# Task 4 · Feedback-based Replanning

开发集 **8/8**，固定正式集 **16/24**。正式集共调用 234 次，受阻 25 次，误停 6 次。此前已查看旧版正式结果，本次为课程集复测。

```mermaid
flowchart LR
 A[RGB 和深度] --> B[OWL-ViT 和多视角投票] --> C[路线搜索] --> D[执行一步]
 D --> E{受阻或循环}
 E -->|是| F[标记禁行格或降低目标权重] --> C
 E -->|否| A
 B -->|近距离且多位置支持| G[停止]
```

[独立策略](strategies/independent.py) · [开发集](results/development.csv) · [正式集](results/formal.csv) · [四组消融与主方法](results/ablation.csv) · [原始日志](results/raw.zip) · [分析报告](report.md) · [全部逐题记录](results/episodes.csv)

下载 HTML 后用浏览器打开 [成功恢复](replays/recovery.html) · [恢复失败](replays/failed_repair.html) · [误停](replays/no_trigger.html)。

## Ubuntu / WSL2 复现

在本目录运行，使用 Python 3.10 和可用的图形显示环境。模型根据目标词检测物体，规划器负责选择动作。

```bash
bash install.sh --owlvit-only
source .venv/bin/activate
python -m nav.prepare
bash scripts/run.sh
```
