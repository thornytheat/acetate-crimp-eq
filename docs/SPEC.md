# 接口与数据契约规范 (`acetate_crimp_eq`)

## 1. 规范特征顺序与配置契约

所有锭位特征向量严格遵循以下六维顺序（配置位于 `config/crimper_spec.json`）：

| 索引 | 字段名 | 物理含义 | 单位 |
| --- | --- | --- | --- |
| 0 | `dope_viscosity_pa_s` | 纺丝原液动力粘度 | `Pa·s` |
| 1 | `stuffer_back_pressure_kpa` | 卷曲箱背压 | `kPa` |
| 2 | `steam_chamber_temp_c` | 蒸汽室湿热温度 | `°C` |
| 3 | `draw_tension_cn` | 牵伸张力 | `cN` |
| 4 | `denier_per_filament` | 单丝纤度 | `dpf` |
| 5 | `crimp_freq_per_cm` | 丝束卷曲频率 | `个/cm` |

回归目标字段为 `elasticity_target_pct`（卷曲弹力百分比 `%`）。

## 2. 周期窗边界与空槽掩码规则

- 卷曲周期窗口 `CycleWindow(window_id, start_ms, end_ms, grace_late_ms)` 采用严格半开区间 `[start_ms, end_ms)`：
  - `cycle_ts_ms < start_ms`：默认作为过窗前样本裁剪；若开启 `allow_late_grace=True` 且满足 `cycle_ts_ms >= start_ms - grace_late_ms`，纳入迟到宽限集合。
  - `cycle_ts_ms >= end_ms`：一律归入下一周期，避免相邻窗口边界样本重复计入。
- 空锭位或微批填充槽位满足以下任一条件即被掩码（对样本数、均值、方差与梯度贡献恒为 0）：
  - `is_padded = True` 或 `spindle_active = False`
  - `cabinet_id` 为空字符串或 `spindle_slot < 0`
  - `base_weight <= 0` 或非有限数
- 规范键为 `(cabinet_id, spindle_slot, cycle_ts_ms, sample_seq, shard_id)`，同批重复键仅保留一条。

## 3. 哨兵隔离、极端尺度与卡丝/长尾裁决

规则配置位于 `config/tow_bounds.json`：

- **传感器哨兵值**：`None`、`NaN`、`±Inf` 以及 `-999.0`、`-9999.0`、`99999.0`。单通道命中时在标准化空间置 `0.0` 并按 `missing_channel_penalty ** missing_count` 衰减权重；缺失通道数超过 `max_missing_channels` 或目标值无效时拒绝该样本。
- **极端尺度与零方差**：当特征值或尺度量级达到 `>= 1e60` 或 `<= 1e-60` 时，自动切换高精度十进制标准化并限幅至 `[-12.0, 12.0]`；当通道标准差 `<= 1e-305` 时输出 `0.0` 并登记零方差保护。
- **物理边界与卡丝降权**：
  - 超出 `physical_limits` 或背压 `>= quarantine_pressure_kpa`（默认 `520.0 kPa`）直接隔离（乘子 `0.0`）。
  - 命中超细旦高卷曲长尾（`denier_per_filament <= 2.1` 且 `crimp_freq_per_cm >= 13.5` 且蒸汽温与背压处于合理区间）标记为 `preserved_fine_tail`，权重乘子保持 `>= 1.0`。
  - 中等背压或张力尖峰按超限比例平滑降权至下限 `jam_weight_floor`（默认 `0.05`）。

## 4. SQLite WAL 表结构

| 表名 | 主键 | 用途 |
| --- | --- | --- |
| `recipe_versions` | `recipe_version` | 工艺配方版本与超参数元数据 |
| `model_head` | `recipe_version` | 各代次最新模型权重、偏置与乐观锁 `revision` |
| `model_checkpoints` | `id` (自增) | 每次提交与回滚的不可变检查点历史 |
| `batch_receipts` | `batch_id` | 批次幂等回执与规范摘要 `payload_digest` |
| `shard_ledger` | `(batch_id, shard_id, cabinet_id)` | 批次内指定卷曲箱位（`cabinet_id`）的分片充分统计量及 `active` / `retracted` 状态；旧版 `(shard_id, batch_id)` 库在启动时自动迁移并以 `cabinet_id=''` 保留历史行 |

> 分片的物理身份是「批次 + 分片号 + 箱位」三元组。不同批次可能复用同一分片号，同一批次的两个箱位也可能上报同号分片；撤回必须精确命中三元组，裸 `shard_id` 仅在全局唯一时允许使用，否则返回 `ShardScopeAmbiguousError`（HTTP `409 shard_scope_ambiguous`）要求调用方补全 `batch_id` 与 `cabinet_id`。

## 5. CLI 与 HTTP 接口规范

### 5.1 CLI 子命令

- `python3 -m acetate_crimp_eq demo [--db PATH]`：执行完整对齐、五态等价校验与幂等重放，输出 JSON。
- `python3 -m acetate_crimp_eq bench --spindles N --batch-size B [--rounds R]`：输出包含 `throughput_spindles_per_sec`、`p95_ms`、`peak_kb` 与 `five_state_passed` 的 JSON 报告。
- `python3 -m acetate_crimp_eq fault-replay [--db PATH]`：演练 `1e9 + delta` 大偏移稳定归约、幂等冲突拦截、乐观锁冲突拦截与分片撤回回滚，并内置同号跨批/同批双箱隔离与并发撤回等价演练。
- `python3 -m acetate_crimp_eq retract --shard SH --batch-id B --cabinet-id C [--reason R] [--db PATH]`：按 `(批次, 分片号, 箱位)` 原子撤回单个故障分片并重算弹力头；`--targets-json '[{"shard_id":...,"batch_id":...,"cabinet_id":...}]'` 可一次原子撤回大批分片（仅重放一轮）。
- `python3 -m acetate_crimp_eq serve --host HOST --port PORT --db PATH`：启动 HTTP 服务。

### 5.2 HTTP 端点

- `GET /healthz` -> `200 OK`，返回 `status`、`journal_mode`、`recipe_versions`。
- `GET /routes` -> `200 OK`，返回端点清单。
- `POST /acetate/crimp/align` -> 请求体包含 `batch_id`、`readings`、可选 `recipe_version`/`window`/`micro_batch_size`/`expected_revision`/`verify_parity`；正常返回 `200`，摘要冲突或乐观锁冲突返回 `409`。
- `GET /acetate/registry` -> `200 OK`，返回各工艺头状态、回执总数、活跃/撤回分片数及最近回执。
- `POST /acetate/shards/retract` -> 请求体包含 `shard_id`，并应携带 `batch_id` 与 `cabinet_id`（箱位；兼容别名 `batch`/`box_id`/`cabinet` 等）与可选 `reason`；也可携带非空 `targets`/`shards` 数组执行批量原子撤回。成功返回 `200` 及回滚后头状态与 `retraction` 记录（含 `batch_id`/`cabinet_id`/`already_retracted`/`previous_revision`/`new_revision`）；精确目标不存在返回 `404 shard_not_found`；裸分片号命中多个批次/箱位返回 `409 shard_scope_ambiguous`；重复撤回同一目标幂等返回 `already_retracted=true` 且不推进修订号。
- `POST /acetate/shards/retract-batch` -> 请求体包含 `targets`（或 `shards`）目标数组，所有目标在同一个 SQLite 事务内标记撤回并只做一次确定性账本重放，返回 `retractions` 列表、聚合 `retraction` 与最终 `head_state`。
- 撤回的账本状态翻转与 `model_head` 权重/偏置回滚、检查点写入在同一事务提交：重算失败或 CAS 失败整体回滚，不会出现「账已销、弹力权重没退」。进程内并发撤回经注册表锁串行化，最终权重等价于剔除全部目标坏片后的一次性重跑。
- `POST /acetate/rules` -> 请求体可包含 `recipe_profile`、`jam_detection`、`fine_denier_tail_policy` 或 `physical_limits`；成功返回 `200`。

## 6. 契约二期扩展预留

1. `POST /acetate/crimp/align` 预留 `lag_context` 可选字段，用于接入上一周期蒸汽箱滞后温度序列。
2. `GET /acetate/registry` 预留 `archive_cursor` 查询参数，用于分页读取历史归档检查点。
3. `POST /acetate/rules` 预留 `drift_thresholds` 分段，用于在线配置超细旦长尾残差告警阈值。
