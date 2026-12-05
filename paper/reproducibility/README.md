# 工具智能体搜索研究复现材料

本目录集中提供论文所用的实验配置、冻结运行记录、搜索树、统计结果、分析脚本、绘图源码及九幅正式图片。目录中的 `results/validation/` 与 `src/paper/mechanism_reconstruction_v1/` 保留了原项目相对路径结构，便于沿论文和实验报告中的文件定位。

## 内容

- `results/validation/SEARCH-MECHANISM-EXTENSION/`：共享树端点评价、终选规则干预、匹配协议、候选槽扩展和新增任务分析；包含报告、原始实验数据、分析脚本及配置记录。仅排除运行日志和试运行临时材料。
- `results/validation/EXP-09/`：基准共享候选树、配对评分、协议及原始树材料。
- `results/validation/COURSE12-FINAL/`：历史主对照、140次参数实验、72次固定状态估值复评及其冻结数据和运行轨迹；旧课程论文草稿不在本复现包中。
- `configs/` 与 `src/configs/`：与基准共享树和新增任务验证有关的任务及运行配置。
- `src/paper/mechanism_reconstruction_v1/paper_zh.md`：论文内容母本；`figures/` 含九幅图及绘图脚本。
- 仓库根目录中的 `agent_eval/`、`tests/` 和其他项目代码为搜索与工具环境实现。

## 复现入口

- 统计结果与逐树证据以相邻 CSV、JSON、JSONL 文件为准；实验报告说明样本、评分范围及统计口径。
- k=3离线端点评价及损失分解见 `results/validation/SEARCH-MECHANISM-EXTENSION/T2_k3端点评价与损失分解.md`，对应逐端点、逐树、共同配对数据位于 `data/m5-k3-full-leaf-replay/`，分析入口为 `scripts/analyze_m5_k3_endpoints.py`。
- 九幅论文图由 `src/paper/mechanism_reconstruction_v1/figures/source/generate_figures.py` 生成，使用本目录中已保存的分析数据。
- 主要分析脚本针对原项目运行环境编写。离线统计脚本读取已保存的数据；`run_` 开头的脚本会启动新的实验流程，需要模型服务。此归档过程未调用模型、未重放运行、未改动实验结果。
- 历史实验运行轨迹与共享树保留在相应 `runs/`、`pools/` 目录；可通过对应实验报告、登记表和配置文件定位。

原始实验数据以已冻结记录为准。本包不包含模型权重或访问凭据；论文中的作者个人信息和课程提交文件不在公开复现材料中。

## CjC 最终修订的离线统计

第7章使用树等权点估计。区间对任务簇有放回抽样 10,000 次（随机种子 20261127），每次抽中的簇带入其所有配对完整树，以树等权求均值。95% 区间为排序后索引 250 和 9750 的值。协议对照保留任务等权口径。

从本目录运行以下脚本，顺序为 M2/M3、M5、规则汇总。脚本读取归档记录，无需模型服务或环境执行。

```text
python results/validation/SEARCH-MECHANISM-EXTENSION/scripts/analyze_m2_m3.py
python results/validation/SEARCH-MECHANISM-EXTENSION/scripts/analyze_m5_k3_endpoints.py
python results/validation/SEARCH-MECHANISM-EXTENSION/scripts/final_closure_stats.py
python src/paper/mechanism_reconstruction_v1/figures/final_cjc/generate_data_figures.py
```

表5、7、9分别使用 data/ 下的 final-closure-rule-effects.csv、m2-m3-analysis-summary.json 及 m5-k3-full-leaf-replay/analysis-summary.json。图12使用 final-closure-rule-effects.csv；最终 CjC 绘图入口和图12三种格式位于上列 final_cjc 目录。生成器还可输出其余正式数据图，运行需要 Matplotlib、NumPy、SimSun 和 Times New Roman。
