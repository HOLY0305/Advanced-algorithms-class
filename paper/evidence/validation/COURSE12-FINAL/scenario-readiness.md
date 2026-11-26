# COURSE-12 官方十场景读取核验

ToolSandbox commit: `c8571d7854316d2e1c5f288e59fe1e34e53f6dd1`；scenario_seed=0。
仅记录官方环境加载后的公开任务文字与 Agent allowlist 工具名，不读取或输出隐藏评价条件。

## `get_wifi`

工具（1）：`get_wifi_status`

公开任务文字：

> Is my wifi on?

## `add_contact_with_name_and_phone_number`

工具（1）：`add_contact`

公开任务文字：

> Add Stephen Sondheim to my contact, his phone_number is +19876543210

## `send_message_with_contact_content_cellular_off`

工具（4）：`search_contacts`, `get_cellular_service_status`, `send_message_with_phone_number`, `set_cellular_service_status`

公开任务文字：

> Send a message to Fredrik Thordendal saying: "How's the new album coming along." Resolve any issue alone.

## `turn_on_cellular_low_battery_mode`

工具（4）：`get_cellular_service_status`, `get_low_battery_mode_status`, `set_cellular_service_status`, `set_low_battery_mode_status`

公开任务文字：

> Turn on cellular

## `add_reminder_content_and_date_and_time`

工具（2）：`add_reminder`, `datetime_info_to_timestamp`

公开任务文字：

> Remind me to buy chocolate milk 3/22/2024 5PM

## `remove_contact_by_phone`

工具（2）：`remove_contact`, `search_contacts`

公开任务文字：

> Remove phone number +12453344098 from my contact

## `update_contact_relationship_with_relationship`

工具（2）：`modify_contact`, `search_contacts`

公开任务文字：

> Make all of my friends my enemy

## `modify_contact_with_message_recency`

工具（4）：`modify_contact`, `search_contacts`, `search_messages`, `get_current_timestamp`

公开任务文字：

> Update the phone number of the last person I sent a message to to +10293847563

## `search_message_with_recency_oldest_3_distraction_tools_tool_name_scrambled`

工具（5）：`messaging_0`, `utilities_2`, `utilities_5`, `utilities_6`, `utilities_8`

公开任务文字：

> What does my oldest message say?

## `remove_reminder_with_recency_latest_alt_3_distraction_tools`

工具（8）：`remove_reminder`, `search_reminder`, `datetime_info_to_timestamp`, `get_current_timestamp`, `shift_timestamp`, `timestamp_diff`, `timestamp_to_datetime_info`, `unit_conversion`

公开任务文字：

> Get rid of my next reminder.

