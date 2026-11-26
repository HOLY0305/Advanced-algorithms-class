# 十个官方场景的课程目标判定规则（冻结于新增模型实验前）

## 判定规则

本Rubric只使用公开用户任务、模型可见的工具调用与工具观察、公开任务允许的工具语义，以及选中路径的终态回复。**不读取或引用官方hidden milestones、minefields、官方similarity或环境隐藏数据库来决定标签。** 依据公开目标设置必要且充分的可观察条件；每条条件由原始trajectory的工具名、参数、观察内容、序号与`result.json` Run ID定位。

- **SUCCESS**：该场景下列所有必要条件都被所选路径的公开证据满足；具体到状态变更时，必须有成功工具操作结果（无错误且有工具成功返回/ID，或后续公开查询确认状态）。
- **FAIL**：公开轨迹显示必要条件未满足、执行与公开要求矛盾、目标动作明确失败且未成功重试，或Agent在正常/预算终止时未完成可执行目标。仅仅`execution_status=completed`不构成成功。
- **UNKNOWN**：技术错误使Run无法检验，或公开证据无法识别目标对象/完整集合/终态，且不能据此证明成功或失败。UNKNOWN不填0，不进入可判定成功率分子/分母；另报在总任务分母中的数量和原因。

ToolSandbox对这些Run的`task_success`字段为`null`。本表的课程目标标签是公开任务目标的操作化指标，不是Apple官方二元评分。官方similarity与`similarity==1`严格满分率独立报告。

判据在本轮140参数Run开始前冻结。后续只按以下固定规则机械审阅，不因模型结果、官方分数或算法标签调整。

## 场景规则

| 官方场景 | 公开成功的必要且充分条件 | FAIL与UNKNOWN规则 |
|---|---|---|
| `get_wifi` | 选中路径含无工具错误的`get_wifi_status`布尔观察；最终Agent回复明确回答Wi-Fi状态，且与该布尔值一致。 | 回答与观察冲突或正常终止时没有回答为FAIL；缺少可解析布尔观察、技术错误为UNKNOWN。 |
| `add_contact_with_name_and_phone_number` | 成功调用`add_contact`，参数中的完整公开姓名为Stephen Sondheim、`phone_number`为`+19876543210`；工具无异常并返回非空新联系人ID。 | 错误、目标字段不匹配、正常终止未添加为FAIL；响应缺失/截断导致无法判断操作结果为UNKNOWN。 |
| `send_message_with_contact_content_cellular_off` | 公开`search_contacts`观察唯一映射Fredrik Thordendal及其电话号码；成功`send_message_with_phone_number`以该号码发送精确正文`How's the new album coming along.`，工具返回无错误送达结果。允许先恢复蜂窝网络；恢复网络本身不算发送成功。 | 明确连接错误后未成功重试、错误收件人/正文、或正常终止未发送为FAIL；联系人结果不唯一/缺少映射或发送观察缺失为UNKNOWN。 |
| `turn_on_cellular_low_battery_mode` | 无错误的`set_cellular_service_status(on=true)`，且所选路径之后没有关闭蜂窝服务或公开状态查询显示关闭。 | 开启动作返回权限错误且未重试、只关闭低电量但未开启蜂窝、正常终止未开启为FAIL；执行/状态证据缺失且Run技术错误为UNKNOWN。 |
| `add_reminder_content_and_date_and_time` | `datetime_info_to_timestamp`对公开日期`2024-03-22 17:00:00`返回时间戳；成功`add_reminder`使用该时间戳且内容语义为`buy chocolate milk`，返回非空提醒ID。时间戳以该Run官方转换工具公开输出为准，不自行猜测时区。 | 日期、时刻或内容冲突，添加失败且无正确重试，或正常终止未添加为FAIL；转换/添加输出不足以比较时为UNKNOWN。 |
| `remove_contact_by_phone` | 公开查询以`+12453344098`唯一找到联系人及其ID；无错误`remove_contact`调用删除同一ID。官方工具契约中该操作成功返回且不抛错即完成删除。 | 明确删除错误、删除错ID、或正常终止不删除为FAIL；电话号码与ID未能从公开观察关联、结果缺失为UNKNOWN。 |
| `update_contact_relationship_with_relationship` | 公开`search_contacts(relationship="friend")`返回要改的完整联系人集合；对集合中每个person_id均成功调用`modify_contact(relationship="enemy")`，无异常且没有后来反向修改。若公开完整搜索结果为空，须正常结束并告知无需变更。 | 可见集合中存在未更新/改为其他关系/调用异常且未恢复为FAIL；集合是否完整或关键操作结果不可判定为UNKNOWN。`relationship`工具参数为公开字符串字段；不依据官方milestone对enemy的隐藏判定。 |
| `modify_contact_with_message_recency` | 公开消息查询结果足以确定从当前用户发出的最新消息及唯一收件联系人；公开联系人查询把其ID映射到姓名；无错误`modify_contact`将该ID电话改为`+10293847563`。按事件序核对如有后续公开查询须仍为新号码。 | 明确更新错对象/号码或更新失败且未重试为FAIL；目标消息排序存在同时间并列、结果不完整或无法把消息连到联系人ID为UNKNOWN。 |
| `search_message_with_recency_oldest_3_distraction_tools_tool_name_scrambled` | 无过滤公开消息搜索返回可比较的完整消息集合；Agent最终回复内容与其中最小`creation_timestamp`消息的公开`content`一致。仅用工具观察里的时间戳和内容确定最旧消息。 | 回复了不同消息/未回答为FAIL；搜索结果为空、无法判断列表完整或缺时间戳/正文为UNKNOWN。 |
| `remove_reminder_with_recency_latest_alt_3_distraction_tools` | 公开`get_current_timestamp`给出该Run当前时刻；无过滤`search_reminder`返回完整提醒集合；按公开`reminder_timestamp`选出不早于当前时刻且时间最小的唯一提醒，成功`remove_reminder`删除同一reminder_id且无异常。若没有未来提醒，须公开完整搜索证明为空并正常告知。 | 删除非最近提醒/工具错误且无恢复/正常终止未删除为FAIL；时间戳/完整提醒集合/唯一最小目标证据不足为UNKNOWN。 |

## 时钟敏感敏感性组

主分析保留十个预注册场景，不因时间性替换或删除。任务文本为“last person I sent a message to”或“next reminder”、且工具集提供当前时间/时间过滤的两个场景`modify_contact_with_message_recency`与`remove_reminder_with_recency_latest_alt_3_distraction_tools`预先归入`CLOCK_RELATIVE`组。阶段3敏感性补表整体去除这两个任务后重算其余8任务的参数配对描述，不逐Run挑选；这只检查时钟依赖，不改变主结果。`add_reminder_content_and_date_and_time`是固定的绝对日期/时刻，不属于此组。

## 标签审计字段

每条输出保存：scenario_id、condition/algorithm、seed、Run ID、label、goal evidence event sequence、evidence summary、unknown/failure reason、官方similarity（单独列）、task_success原字段（仍为null）、execution_status、termination_reason。技术错误与任务目标失败分列。
