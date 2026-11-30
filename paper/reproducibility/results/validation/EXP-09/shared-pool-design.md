# 共享工具状态候选树设计

## 数据对象

`agent_eval/shared_pool.py` 提供一个实验入口，复用现有 `ToolSandboxEnvironmentAdapter`、`ModelAdapter`、候选解析与公开 value 提示、`rank_nodes`/`retain_beam`。原 M3/M4 工作流与既有 Runner 默认路径不修改。

池以节点 ID 为唯一状态路径键。根节点保存一次官方初态与公开 Agent 消息；非根节点保存父节点、语义动作、工具调用 ID、真实官方工具观察、Agent 可见上下文、官方分支快照、value 原始响应/解析分数、子节点列表，以及 `available_by`/`scored_by` 策略标签。每个候选槽保存原始模型响应、schema 校验、去重决定、关联节点及观察。池文件不含 API Key。

节点 ID 由 `sha256(parent_id + NUL + canonical_action_signature)[:16]` 生成；finish 的签名固定为 `finish`。候选与 value 的模型 seed 分别由 `sha256(EXP09, base_seed, node_id, slot, phase)[:32 bits] mod 2^31` 派生，同一节点不会受两个策略的创建顺序影响。

## 联合扩展与策略前沿

```text
初始化唯一官方初态 root
frontier_G = [root]; frontier_B = [root]
while 任一策略仍可运行:
    parents = 按 G 前沿后 B 前沿次序去重后的父节点并集
    for parent in parents:
        consumers = {策略 | parent 在该策略当前前沿且预算未停止}
        for slot in [0, 1]:
            若 consumers 均无法预留本次调用，停止这些策略
            否则只调用一次 Qwen，记录原始响应和实际 usage
            解析候选、做公开 schema 校验和父节点内动作去重
            对合法唯一工具动作：
                consumers = 执行预算仍允许的策略
                只 fork 一次、只执行一次官方工具，保存观察及上下文
            对每个可见子节点：若至少一个策略能预留 value 调用，
                只调用一次估值器，保存原始 JSON 和解析分数
                仅将该子节点标记为其可负担这次估值的策略可访问
    对每个仍可运行的策略单独取本层可评分后继：
        retained, pruned = retain_beam(children, width)
        width_G=1；width_B=2
    分别维护 terminal/frontier/预算停止/异常状态
分别对各自选中节点的环境 fork 副本调用官方评价器
```

候选生成及节点内容只存在一份；`frontier_G` 和 `frontier_B` 是不同节点 ID 序列。value 估值的“可见”由 `scored_by` 指定，防止某策略因另一策略有预算而免费看到分数。若模型响应/工具异常只涉及当前策略可达节点，该策略记录技术状态；另一策略仍可处理其自身剩余前沿。

## 两种账本

- `physical_build_cost`：唯一真实 completion、预检查次数、实际报告 token usage、真实工具执行与工具未知执行尝试数、fork 和两份最终评价调用。共享候选/估值仅物理计一次。
- `logical_policy_cost`：对各策略单独拥有的 `BudgetManager` 记账。共享模型调用按实际消费该节点结果的策略分别记请求和 usage；合法动作的工具执行按实际可达、且工具预算允许的策略记数。严格使用配置的 64k/48/32 上限。

策略逻辑成本由离线重放复算；请求失败或 usage 不全时保留未知请求数，token 总值为 `null`，不视为 0。物理支出只表示共享池实验本身实际资源，不作为策略节省的成本。Pool 重放没有模型或环境调用接口，只读取已经固定的候选、value 和策略预算记录。

## 禁止的信息流

官方 milestone、minefield、similarity 仅在搜索终止后进入各自的 `official_evaluation`。模型请求上下文只含任务文本、官方工具 schema 与当前路径 Agent 可见消息。状态 snapshot 仅供审计和复算，永不进入候选或 value 请求。
