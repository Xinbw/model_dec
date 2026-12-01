# AI 模型可信与安全评测平台

这是根据 [初版设计方案](docs/PLAN.md) 开发的**早期原型**，面向本地 PyTorch 图像分类模型和带标签图像。项目目前包含模型与数据接入、正常性能和图像扰动评测、ART FGSM/PGD 与原作者 AutoAttack 的集成代码、JSON/HTML 报告、命令行、仅绑定本地的界面和禁止宿主回退的 Docker 启动器。

> 当前开发环境已在 CPU 上完成合成数据测试，并使用公开 CIFAR-10 测试样本和预训练模型完成[小规模冒烟验证](docs/PUBLIC_SMOKE.md)。这些测试直接调用内部函数，**不验证 Docker 边界，也不是正式公开基准或真实用户验收**。当前环境没有 Docker 或 GPU，真实容器隔离、正式公开案例和真实用户测试均尚未完成；依赖亦尚未形成经过发布安全审查的锁文件。请勿用于生产或得出安全认证结论。

## 当前边界

- 运行评测必须使用已审核的本机 Docker 镜像；缺少容器或必要安全能力会拒绝执行，不在宿主机静默回退。
- 当前隔离器只允许 **CPU**，没有开放 GPU；CUDA 参数会失败。高风险模型仍需评估比容器更强的隔离方式。
- 仅内置 `torchvision_resnet18` 和 `robustbench_standard_cifar10` 工厂，不执行用户提供的任意 Python 模型代码；请先确认权重与实现严格匹配。自定义架构接入尚需开发和审查。
- 模型必须能够返回 logits；权重首选 safetensors。`.pt/.pth` 的发布审核版本白名单当前为空，故默认**禁用**，不可通过任务配置自行绕过。
- CIFAR-10 读取官方 binary 版本；CIFAR-10-C 读取本地预生成文件。用户图像使用独立本地变换，不冒称 CIFAR-10-C。manifest 图片可通过 `dataset.image_resize_mode` 指定 `bilinear`（默认）或 `bicubic`，报告记录实际插值方法。
- 标准 AutoAttack 必须使用原作者实现并核对完整 commit；已在合成小模型上与原实现对照，公开数据及部署环境中的完整评测尚未验证。输入、模型、类别及随机性不满足条件时应标记未支持。
- 当前资源准备由用户完成：项目不附带模型权重、CIFAR 数据、wheel 依赖或 AutoAttack 源码；也不能将声明式配置或测试通过视为用户业务安全证明。

## 目录

```text
app/              宿主 CLI、仅本地 Web、隔离启动器、隔离 worker、模型/数据适配、攻击与报告
tests/            无需真实模型的逻辑与隔离模拟测试
examples/         任务配置示例（未确认，需用户修改）
docs/PLAN.md      设计方案
Dockerfile        离线构建配方；需要用户准备可信基础镜像与依赖
requirements.in   待审核的依赖输入清单，不是锁文件
requirements.lock 占位文件，不是已审核或可交付依赖锁
```

## 当前环境可运行的测试

```bash
python3 -m unittest discover -s tests -v
python3 -m compileall -q app tests
```

基础测试使用模拟或合成数据，依赖 `numpy`、`Pillow`。若安装了 PyTorch、torchvision、safetensors、ART 和具有可验证原始 commit 的 AutoAttack，将额外运行 CPU 合成模型集成测试；这些测试仍不能替代公开数据、Docker、GPU 和用户侧验收。请勿把测试产生的缓存、用户数据、权重、报告或日志提交到仓库。

## 评测运行环境准备

以下步骤需在**具备 Docker 的用户侧或开发侧机器**完成。Docker 启动器要求非 root 执行用户、本地 Unix Docker socket、seccomp 及可用资源限制。Docker daemon、基础镜像、宿主内核和经审核模型代码均属于可信边界。默认禁网、只读输入、非 root 仍不能保证未知代码绝对安全。必须在目标环境完成专门的隔离验收。

1. 审核并准备具有 Python、pip、git 和构建能力的本地基础镜像，使用不可变 `sha256:...` 镜像 ID。
2. 在受信环境审核 `requirements.in`、PyTorch 官方安全公告及相互兼容版本，生成包含**全部传递依赖的精确版本及哈希**的 `requirements.lock`，并下载相应 wheel 到 `wheelhouse/`。仓库中的 `requirements.lock` 只是占位；不得当作已审核锁文件。
3. 将原作者 [AutoAttack](https://github.com/fra31/auto-attack) 克隆到 `vendor/autoattack-source/`，审核并检出完整 40 位 commit；安装过程需要保留 Git 信息以记录 PEP 610 来源。该目录和 wheel 默认不提交。
4. 完成许可证核查；镜像构建期间使用 `--network=none`，且需要的依赖全部从本地提供。

示意命令（需要替换变量；不能直接照抄占位值）：

```bash
cd model_dec
export REVIEWED_BASE_IMAGE='sha256:替换为本地基础镜像ID'
export AUTOATTACK_COMMIT='替换为经过审核的40位提交SHA'
docker build --network=none \
  --build-arg BASE_IMAGE="$REVIEWED_BASE_IMAGE" \
  --build-arg AUTOATTACK_COMMIT="$AUTOATTACK_COMMIT" \
  -t ai-trust-worker:reviewed .
export AI_TRUST_IMAGE_ID="$(docker image inspect --format '{{.Id}}' ai-trust-worker:reviewed)"
```

构建配方要求所有依赖能离线安装，并检查必要模块可导入；空锁文件或缺少包会导致构建失败。此 Dockerfile 在当前开发环境**尚未实际构建**，需要在目标机器测试、修复兼容问题并完成漏洞审查；锁文件、镜像 ID 固定不等于永久安全。

## 创建一个公开示例任务

任务目录采用下列结构，所有 `job.json` 文件路径都相对于 `input/`；权重、图片、日志、运行结果留在本地。

```text
jobs/public_demo/
  input/
    job.json
    model/standard.safetensors
    cifar-10-batches-bin/test_batch.bin
    CIFAR-10-C/labels.npy
    CIFAR-10-C/gaussian_noise.npy
    CIFAR-10-C/gaussian_blur.npy
    CIFAR-10-C/brightness.npy
  runs/               运行时自动创建
```

将 `examples/job_public.example.json` 复制成 `jobs/public_demo/input/job.json`；在本地准备并核对对应类别的真实权重和公开数据。示例仅选 8 张样本进行冒烟测试，不是 1,000 样本的正式验收。示例中的权重 SHA、映射确认、时间、logits 和预处理确认均为占位/未确认状态；只有用户完成审核之后才应填写或改为 `true`。不要把确认作为自动生成的默认事实。

可用本地命令计算权重哈希：

```bash
sha256sum jobs/public_demo/input/model/standard.safetensors
```

确保模型工厂、权重结构、输出 logits、类别顺序、训练时预处理、实际部署推理行为一致，并认真审查例子中的声明。运行命令（公共参数放在子命令前）：

```bash
python3 -m app.cli --jobs-root ./jobs run public_demo
```

或启动只绑定 `127.0.0.1` 的本地界面：

```bash
python3 -m app.cli --jobs-root ./jobs web --port 8765
```

镜像 ID 可用环境变量 `AI_TRUST_IMAGE_ID` 提供，或用 `--image-id` 指定。每次运行生成新的 `runs/<run_id>/`，包含本地 `result.json` 与 `report.html`。日志和报告也可能含敏感信息，导出前由用户审核。界面不对公网开放；要从远程电脑访问，需用户在自己的网络环境采用受控的本地端口转发，不应直接绑定公网。

`tests.attacks` 可选 `fgsm`、`pgd`、`autoattack_standard`。AutoAttack 还需在 `tests.attack_config.autoattack_commit` 写入与已审核离线源码一致的完整提交 SHA；不满足 logits、确定性、依赖或 commit 条件时会标记不支持。可选 `tests.attack_indices` 是相对于加载后数据集的索引位置列表，留空则使用全量。正常测试与图像扰动仍使用完整选定数据。模型、样本及各项实际运行状态以报告为准。

## 两份结果比较

```bash
python3 -m app.compare jobs/public_demo/runs/first/result.json jobs/public_demo/runs/second/result.json
```

对比工具仅在数据、索引、映射、预处理、测试参数和依赖等条件充分匹配时给出同口径差值；字段缺失或条件不匹配时只并列展示并说明原因。

## 结果解释

- `completed` 只表示**该次配置请求的项目**按当前程序返回完成，不代表方案的所有验收项目完成，更不代表模型安全。
- `partial`、`not_supported`、`not_executed`、`failed` 不等于通过；完整攻击候选无效或未解决时不能将其计为鲁棒正确。
- 指标记录分子、分母和口径；经验鲁棒准确率仅描述固定样本与威胁条件下有限攻击的结果，可能高于该样本的最坏情况鲁棒准确率。
- CIFAR-10-C 子集不是完整标准 mCE；公开数据结果不能直接代表真实业务表现。

## 剩余工作

1. 在目标部署环境审查并锁定依赖与 AutoAttack commit；验证公开模型权重与工厂相互兼容。已完成公开预训练模型的小样本 CPU 冒烟验证，正式公开案例及 RobustBench Standard 权重仍需验证。
2. 实测真实 Docker 沙箱、文件权限、网络隔离、资源约束和无害恶意载荷，安全结果只能覆盖已测场景。
3. 运行官方公开案例，验证 10,000 张正常/扰动和 1,000 张攻击子集、四个标准 AutoAttack 组件及独立参考计算，记录实际耗时与显存。
4. 验证用户模型适配、类别确认、前处理与数据格式，补充所需架构；明确多框架和扫描时限是否属于后续正式目标。
5. 补足设计方案尚未完成的研究与实际用户验收，按实际结果更新本文件。

### 生成公开案例的 1,000 张攻击子集

官方 CIFAR-10 测试数据使用完整 10,000 张时，可先用以下命令独立保存固定样本索引（每类 100 张，seed 42），再将该 JSON 数组的内容填入 `job.json` 的 `tests.attack_indices`。这些值是**数据集加载后的位置索引**；若 `dataset.indices` 改为子集，须重新按该子集的位置映射，不得直接沿用全数据集索引。

```bash
python3 scripts/create_cifar10_attack_indices.py \
  jobs/public_demo/input/cifar-10-batches-bin/test_batch.bin \
  jobs/public_demo/input/attack_indices.json
```

当前隔离器的 `fsize` 是**单个输出文件**大小限制，并非输出目录总配额；需要由部署方提供并验证文件系统级的总配额。容器 UID 映射、只读挂载和输出目录的实际可写性，也必须在目标 Docker 环境实测。
