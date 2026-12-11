> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# 醋酸纤维素二醋片丝束卷曲弹力微批梯度累积与重排等价 (`acetate_crimp_eq`)

面向醋酸纤维素二醋片纺丝卷曲箱多锭位工况的微批梯度累积、乱序分片等价归约与弹力残差对账服务。纯 Python 3.11 标准库实现，零第三方依赖，本机可直接运行单测与命令行探测。

## 本机快速验证（纯 Python 3.11）

无需安装任何第三方依赖，在项目根目录直接执行全量测试与 CLI 探测：

```bash
# 运行标准库全量单元测试
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v

# 如本机已安装 pytest 也可直接执行
PYTHONPATH=src pytest -q

# 运行端到端卷曲弹力对账演示（含五态等价验证与幂等重放）
PYTHONPATH=src python3 -m acetate_crimp_eq demo

# 运行 O(N) 吞吐、P95 延迟与 tracemalloc 峰值内存基准
PYTHONPATH=src python3 -m acetate_crimp_eq bench --spindles 600 --batch-size 16

# 运行大偏移数值稳定、幂等冲突、乐观锁与迟到锭位撤回回滚演练
PYTHONPATH=src python3 -m acetate_crimp_eq fault-replay

# 按「批次 + 分片号 + 箱位」精确撤回（同号别批/同批兄弟箱不受影响，账与权重原子生效）
PYTHONPATH=src python3 -m acetate_crimp_eq retract --db ./tow_registry.sqlite \
  --batch-id BATCH-001 --shard SH-07 --cabinet-id CAB-A2 --reason spinneret_blockage

# 启动本机 HTTP 诊断与对齐服务（默认监听 8080）
PYTHONPATH=src python3 -m acetate_crimp_eq serve --host 127.0.0.1 --port 8080 --db ./tow_registry.sqlite
```

## 领域模块与架构

系统按严格无环依赖图（DAG）拆分为七个物理独立子包（位于 `src/acetate_crimp_eq/`）：

- `flake_ingest`：纺丝卷曲箱多锭位批次接入、半开卷曲周期窗 `[start_ms, end_ms)` 边界裁剪、空锭位与填充槽位掩码、规范键微批与分片切分。
- `dope_scaler`：版本化原液粘度、卷曲背压、蒸汽室温度、牵伸张力、单丝纤度、卷曲频率缩放，隔离传感器缺失哨兵、兼容极端尺度（`1e120` / `1e-120`）并保护零方差通道。
- `cabinet_judge`：卷曲箱卡丝与背压/张力尖峰降权拦截、物理上下界裁决，同时显式保留超细旦高卷曲长尾丝束正常工况。
- `stuffer_merge`：基于规范排序与 50 位精度 `Decimal` 锚点平移的二阶充分统计量归约，抵御 `1e9 + delta` 大偏移抵消并保证单条、微批、合批、乱序与多分片五态严格等价。
- `crimp_stepper`：工艺代次锁定的加权岭回归微批梯度累积、工艺换版自动重置缓冲与 L2 梯度范数限幅推进。
- `tow_registry`：SQLite WAL 持久化注册表，覆盖工艺版本登记、批次幂等回执、检查点快照、乐观锁冲突检测及故障锭位分片撤回回滚。
- `elastic_parity`：批前/批后加权弹力残差直接对账、五态等价对拍验证器以及线性复杂度吞吐/P95/内存基准。

详细架构与接口契约见 [docs/DESIGN.md](docs/DESIGN.md) 与 [docs/SPEC.md](docs/SPEC.md)。

## HTTP 接口一览

服务端基于 Python 标准库 `ThreadingHTTPServer`，提供以下领域端点：

- `GET /healthz`：检查服务存活与 SQLite WAL 日志模式。
- `GET /routes`：列出所有已注册路由。
- `POST /acetate/crimp/align`：提交卷曲箱微批读数，执行裁剪、裁决、缩放、等价归约与持久化提交。
- `GET /acetate/registry`：查询各工艺版本当前模型头状态、批次去重计数及分片账本统计。
- `POST /acetate/shards/retract`：按 `batch_id` + `shard_id` + `cabinet_id`（批次/分片号/箱位）精确撤回故障分片，账本标记与弹力权重回滚在同一事务原子生效，并按剩余有效分片确定性重算；支持 `targets` 数组批量原子撤回与 `POST /acetate/shards/retract-batch`。
- `POST /acetate/rules`：在线注册新工艺缩放配置或调整卷曲箱卡丝/长尾判定阈值。

## 可选 Docker Compose 启动

如需在独立容器中运行单实例服务（宿主机端口 `18551` 映射至容器 `8080`），可在完成本机验证后执行：

```bash
docker compose up -d --build
curl -fsS http://127.0.0.1:18551/healthz
docker compose down
```
