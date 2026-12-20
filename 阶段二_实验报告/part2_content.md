# 阶段二验收报告：Task 1 / Task 5 / Task 6 与网页可视化

> 本文件按四个部分整理阶段二验收内容：前三部分分别说明 Task 1、Task 5、Task 6 的任务内容、数据与训练方式，并逐张讲解训练过程图；第四部分说明网页可视化的实现过程。
>
> 说明：文中的训练过程图由实训环境中的 `plot_task1_5_6_curves.py` 读取已有训练日志和结果 JSON 生成，没有重新训练。坐标轴与图例使用英文，是为了避免实训容器缺少中文字体时出现方框。

<!--CELL-->

## 一、Task 1：基于 SwinIR 的图像超分辨率

### 1.1 任务内容、数据与训练方式

Task 1 是**单图像超分辨率**（Single Image Super-Resolution, SISR）：输入一张低分辨率（LR）图像，模型输出一张高分辨率（HR）图像。本次实验包含 ×2 和 ×4 两种放大倍数。评价指标为 PSNR（峰值信噪比，单位 dB，越高越好）和 SSIM（结构相似性，0~1，越高越好），均在 Y 通道上计算，并去掉图像边界像素。

数据划分如下：

| 用途 | 数据 | 数量 |
|---|---|---|
| 训练 | `DIV2K_train_HR` | 800 张 HR 图像 |
| 验证 | `DIV2K_valid_HR` | 100 张图像，每张取一个固定的中心 256×256 HR patch，共 100 个验证样本 |
| 测试 | Set5 / Set14 / B100 | 5 / 14 / 100 张，共 119 张 |

训练方式：

- 模型是 **SwinIR**；LR 图像由 HR 图像经 bicubic 下采样得到。训练时每一步从图像中随机裁 32×32 的 HR patch，并配合水平/垂直翻转和转置，batch size=4，使用 L1 loss 和 Adam 优化器。
- stage1：×2 和 ×4 都从随机初始化开始，各训练 2000 个 optimizer update；初始学习率 2e-4，第 1500 步后学习率乘以 0.5。
- stage2：在 ×4 的 2000 步 checkpoint 上继续训练到 6000 步，增加 4000 步；继续加载保存的优化器与学习率调度器状态，并在 2000/4000/6000 步做验证。
- stage3：从 6000 步 checkpoint 出发，训练三个各 1000 步的分支：
  - `A_control32`：patch=32，lr=1e-4；
  - `B_patch48`：patch=48，lr=1e-4；
  - `C_lr_half`：patch=32，lr=5e-5。
  
  stage3 只根据 100 个验证 patch 选择分支。规则是：验证 PSNR 至少比 6000 步 baseline 高 0.01 dB，且 SSIM 不低于 baseline，再在满足条件的分支中取 PSNR 最高的一个。最终选中 `C_lr_half`。
- 验证集是 100 张固定中心 patch，测试集是 Set5/Set14/B100；两者不参与训练，测试集也没有参与分支选择。

> 按照 demo 的 `pass_check` 规则（相对 bicubic 的 PSNR 提升 ≥0.5 dB，且 SSIM 不低于 bicubic）：×2 的三个测试集全部通过；×4 最终只有 Set5、Set14 通过，B100 的最终 PSNR 提升为 0.425 dB，没有通过。下面各图会分别给出训练过程证据和测试结果。

<!--CELL-->

### 1.2 训练过程图讲解

#### 图 1-1 ×2 / ×4 训练损失与 stage3 分支损失

![Task 1 x2/x4 training loss](figs/phase2_report/task1_training_loss.png)

- **图的参数**：图的左半部分是 ×2（蓝）和 ×4（橙）两条训练损失曲线，横轴是 optimizer update（优化器更新步数），纵轴是训练损失（50 步滑动平均），虚线标出 2000 步的阶段分界；右半部分是 stage3 的三个分支 A、B、C，横轴同样是更新步数，从约 6001 步开始，每个分支 1000 步。
- **图中内容**：左图中两条曲线都从较高位置快速下降：×2 的损失最终约为 0.020，×4 约为 0.033；×4 的损失始终高于 ×2。右图中 A、B、C 三条曲线在 0.026~0.034 之间波动，没有出现某一个分支明显更低的情况，`C_lr_half` 在末段略低，但差距不大。
- **结果判断**：训练损失在两种放大倍数下都持续下降，优化过程正常，没有发散。×4 比 ×2 更难，损失更高是合理现象。stage3 的损失差距较小，说明三个分支都能继续训练，但仅凭训练损失不能判断谁更好，需要看后面的验证/测试指标；B 分支也没有带来明显的损失优势。

<!--CELL-->

#### 图 1-2 ×4 的验证 PSNR 与 stage3 分支对比

![Task 1 validation PSNR](figs/phase2_report/task1_validation_psnr.png)

- **图的参数**：左图横轴是 optimizer update，纵轴是 PSNR（dB）；橙色线是 ×4 选定路径在 2000/4000/6000/7000 步的验证 PSNR，灰色虚线是 bicubic 在验证集上的 PSNR。右图是 6000 步 baseline 与 stage3 三个分支的验证 PSNR 柱状图。
- **图中内容**：左图验证 PSNR 从 27.083 提升到 27.175，再略降到 27.158，最后在 7000 步升到 27.210；右图中 baseline6000 为 27.158，A 为 27.210，B 为 27.207，C 为 27.210。三个分支都满足选择规则，最终按 PSNR 取 C。
- **结果判断**：验证 PSNR 整体是上升的，但与 6000 步相比，stage3 只提升了约 0.052 dB，提升幅度很小；A 和 C 几乎并列，B 反而略低，而且后文显示 B 的训练成本更高。因此 stage3 的调参收益非常有限，主要价值是验证了三种分支方案并给出了一个选择依据，而不是带来了显著的质量飞跃。

<!--CELL-->

#### 图 1-3 ×4 在 Set5 / Set14 / B100 上的测试 PSNR 进阶

![Task 1 test PSNR progression](figs/phase2_report/task1_test_psnr.png)

- **图的参数**：三个面板分别是 Set5、Set14、BSD100；横轴为 `bicubic → ×4@2000 → ×4@6000 → ×4@7000`，纵轴为测试集 PSNR；每张图上的虚线是 `bicubic + 0.5 dB`，也就是 demo 的 PSNR 参考门槛。
- **图中内容**：三个测试集的 PSNR 都随训练阶段推进而上升。最终 ×4@7000（选定的 C 分支）的数值为：Set5 29.276（相对 bicubic +0.845 dB）、Set14 26.636（+0.544 dB）、B100 26.382（+0.425 dB）。Set5、Set14 在最终达到门槛，B100 的点和线仍低于虚线。
- **结果判断**：从测试集看，×4 的训练确实使性能逐步提高，但绝对提升幅度有限，特别是 B100 从 2000 步到 7000 步只提升了约 0.071 dB；最终 B100 仍未通过 0.5 dB 参考门槛。结合 ×2 的结果（Set5/Set14/B100 为 34.78/31.29/30.48，均通过），可以看出 ×4 是更困难的任务，现有 ×4 模型仍有明显改进空间。这是训练趋势“正常”但最终质量“未全部达标”的情况。

<!--CELL-->

#### 图 1-4 各阶段/分支的训练耗时与峰值显存

![Task 1 compute cost](figs/phase2_report/task1_compute.png)

- **图的参数**：横轴是配置（×2、×4 的 stage1、stage2 ×4，以及 stage3 的 A/B/C）；左图纵轴是每 1000 个 optimizer update 的耗时（秒，越低越快），右图纵轴是峰值保留显存（peak reserved MUSA memory，单位 MiB，越低越省显存）。
- **图中内容**：stage1 的 ×2、×4 分别约 225.2、221.4 秒/1000 步；stage2 ×4 约 220.3 秒/1000 步；A、C 约 224.6、224.1 秒/1000 步；B 达到 329.2 秒/1000 步。峰值显存方面，x2/x4 的 stage1、stage2 和 A 均为约 480 MiB，C 约 488 MiB，B 高达 1118 MiB。
- **结果判断**：B（patch=48）的训练速度明显更慢、峰值显存也明显更高，但在图 1-2 的验证 PSNR 中并未带来优势，因此从成本/收益比看 B 不是好选择；A 和 C 的成本接近。还需要说明：现有训练日志没有逐 step 的 GPU 利用率采样，因此这张图只能展示耗时和峰值显存，不能展示 GPU 利用率曲线。

<!--CELL-->

#### 图 1-5 Task 1 调参总览（验证 PSNR 与最后 100 步损失）

![Task 1 tuning overview](figs/phase2_report/task1_tuning_overview.png)

- **图的参数**：横轴是配置，从左到右为 ×4@2000、×4@6000，以及 stage3 的 A/B/C 三个分支；左侧蓝色纵轴是验证 PSNR（dB，越高越好），右侧橙色纵轴是最后 100 个 update 的平均训练损失（越低越好）。
- **图中内容**：验证 PSNR 从 ×4@2000 的 27.083 上升到 ×4@6000 的 27.158，再到三个分支的 27.210/27.207/27.210；训练损失则从 2000 步到 6000 步明显下降，三个分支的损失在 0.0285~0.0295 左右。C 的验证 PSNR 最高，A 与其基本持平，B 略低。
- **结果判断**：这张图把“损失下降—验证性能提升”的过程放在了一起，说明调参方向总体正确，也说明 stage3 相对 stage2 的增益很小。选择 C 是基于验证 PSNR 和 SSIM 规则做出的，并非根据测试集挑选；但最终测试中 B100 没有达到 0.5 dB 门槛，所以调参结论应当表述为“有提升，但 ×4 未全面达标”，不能写成“×4 已通过所有指标”。

<!--CELL-->

### 1.3 Task 1 小结

- 训练过程真实且可复现：stage1 两档 ×2/×4 的损失均下降；stage2 将 ×4 续训到 6000 步；stage3 比较了三个分支并保存了每一步的验证结果。
- 最终结果：×2 的测试结果全部通过；×4 的 Set5/Set14 通过，但 B100 的 PSNR 提升只有 0.425 dB，未达到 0.5 dB 参考线。
- 成本方面：`B_patch48` 的峰值显存约 1118 MiB，明显高于其他配置的约 480 MiB，且速度更慢；在验证指标没有优势的情况下，B 不是合理选择。
- 局限：x4 最终质量仍有空间；stage3 的验证收益很小；训练日志没有 GPU 利用率数据。

<!--CELL-->

## 二、Task 5：基于 DepthNet 的单目深度估计

### 2.1 任务内容、数据与训练方式

Task 5 是**单目深度估计**：输入一张 RGB 图像，输出每个像素的深度预测。任务使用 NYU Depth V2 数据集。原始 `.mat` 文件包含 1449 张图像；按照官方 Eigen split 划分为：

| 用途 | 数量 | 说明 |
|---|---|---|
| 训练 | 795 张 | 官方 Eigen split 的 `trainNdxs` |
| 验证/测试 | 654 张 | 官方 Eigen split 的 `testNdxs`；本次用它计算最终指标，没有单独的 dev |
| 合计 | 1449 张 | 输入被缩放到 128×160 |

> 数据量说明：`run_result.json` 中的 `budget` 字段保留了脚本默认参数 `train_samples=32`、`val_samples=8`，但实际 DataLoader 使用的是官方 split 的全部 795/654 张，训练循环也是按完整 795 张执行的；本文的数据量以实际训练循环为准。

训练方式：

- 模型是轻量的 **DepthNet**：三层卷积（24/48/64 通道），再上采样回输入分辨率，用 Softplus 保证深度为正。没有使用预训练深度模型。
- 训练 5 个 epoch，Adam 优化器，学习率 1e-3，batch size=4，在 MUSA 上训练。
- 比较两种损失：
  - `log`：只用**尺度不变的对数深度损失**（SILog），只对有效深度像素计算；
  - `combined`：在 SILog 基础上加入权重 0.1 的**梯度匹配损失**（在 log-depth 上匹配水平和垂直方向的梯度）。
- 评价指标：
  - RMSE：均方根误差，单位米，越低越好；
  - AbsRel：绝对相对误差，越低越好；
  - δ1.25：预测值与真实值之比在 1.25 倍以内的像素比例，越高越好。
  - 上述指标只在有限且大于 0 的有效深度像素上计算。
- 重要说明：两组实验只在最后训练结束后计算一次验证指标，中间只记录训练损失；因此没有逐 epoch 的 RMSE/δ1.25 曲线。训练损失中 `combined` 多了一个梯度项，数值本身也不能和 `log` 直接比较。

<!--CELL-->

### 2.2 训练过程图讲解

#### 图 2-1 Task 5 逐 epoch 训练损失

![Task 5 epoch loss](figs/phase2_report/task5_epoch_loss.png)

- **图的参数**：横轴是 epoch（1~5），纵轴是该 epoch 所有 batch 的平均训练损失，蓝色圆点为 `log`，橙色方块为 `combined`。
- **图中内容**：两条曲线都单调下降：`log` 从 0.2387 降到 0.1973，`combined` 从 0.2407 降到 0.2002。`combined` 的损失始终略高。
- **结果判断**：优化过程稳定，5 个 epoch 内没有振荡或发散，说明训练流程正常。`combined` 数值较高主要是因为它的损失里额外包含 0.1 倍梯度项，并不意味着梯度版本训练得更差；两者不能只看训练损失分高低。

<!--CELL-->

#### 图 2-2 Task 5 最终测试指标

![Task 5 final metrics](figs/phase2_report/task5_final_metrics.png)

- **图的参数**：三个子图的纵轴分别是 RMSE（m）、AbsRel 和 δ1.25；横轴是 `log` 与 `combined` 两种损失。由于两者数值非常接近，纵轴做了放大，图标题已注明这一点；RMSE 和 AbsRel 越低越好，δ1.25 越高越好。
- **图中内容**：`log` 的 RMSE/AbsRel/δ1.25 为 1.3182/0.4279/0.3911，`combined` 为 1.3184/0.4301/0.3912。`log` 在 RMSE 和 AbsRel 上略好，δ1.25 也高约 0.00009；差异非常小。
- **结果判断**：从指标看，`combined` 的梯度匹配项没有带来收益，`log` 略好，但差距基本可以视为同一水平。更值得关注的是绝对质量：δ1.25 只有约 0.39，说明只有不到 40% 的有效像素落在 1.25 倍误差内；AbsRel 约 0.43、RMSE 约 1.32 m，说明这个 DepthNet 只是轻量基线，深度预测精度有限。训练趋势是好的，但最终深度质量并不理想。

<!--CELL-->

#### 图 2-3 Task 5 训练时间与峰值显存

![Task 5 compute](figs/phase2_report/task5_compute.png)

- **图的参数**：左图横轴是两种损失，纵轴是总训练耗时（elapsed seconds）；右图是峰值 MUSA 显存，分别展示 allocated（已分配）和 reserved（已保留）的 MiB 数。
- **图中内容**：`log` 记录耗时 155.5 秒，`combined` 为 128.6 秒；两组显存完全相同，allocated 均为 80.1 MiB，reserved 均为 110.0 MiB。
- **结果判断**：显存占用相同，说明增加梯度项没有改变峰值显存。耗时上 `combined` 反而更短，但训练顺序、缓存状态和系统负载都会影响总时间，因此不能据此说 `combined` 损失计算更快；它更适合作为“量级参考”，而不是效率比较的结论。

<!--CELL-->

#### 图 2-4 Task 5 两种损失设计对比

![Task 5 loss design comparison](figs/phase2_report/task5_tuning_overview.png)

- **图的参数**：左右两个面板分别比较最终 RMSE 和最终 epoch 的训练损失；横轴都是 `log` 与 `combined` 两种损失设计。左图纵轴是 RMSE（m），右图纵轴是最终训练损失。
- **图中内容**：最终 RMSE 从 `log` 的 1.3182 变为 `combined` 的 1.3184，最终训练损失从 0.1973 变为 0.2002。`combined` 在两个指标上都略高。
- **结果判断**：两种损失设计的最终结果非常接近，`combined` 没有显示出优势，验证了 Task 5 的主要结论：在这个轻量 DepthNet 上，额外梯度损失没有带来可见的质量提升。这里只有两个配置，不能把它描述成“多阶段超参数调参”；它更准确的定位是“损失函数对照实验”。

<!--CELL-->

### 2.3 Task 5 小结

- 训练损失稳定下降，说明训练流程能够正常优化。
- 最终指标：`log` 的 RMSE/AbsRel/δ1.25 略优于 `combined`，但二者差距很小；整体深度精度仍偏低，属于轻量基线水平。
- 缺少逐 epoch 的验证性能，因此无法画“每轮验证 RMSE/δ 逐渐提升”的图；训练结果只能由 5 个 epoch 损失和最终一次验证来支撑，这是 Task 5 的明显不足。
- 显存数据说明两种损失峰值占用一致；现有日志没有 GPU 利用率采样。

<!--CELL-->

## 三、Task 6：基于 BERT 的门店评论三属性情感分析

### 3.1 任务内容、数据与训练方式

Task 6 是**门店评论的三属性细粒度情感分析**。一条评论同时判断三个属性：

- 菜品（Food，对应 Food#Taste）
- 服务（Service，对应 Service#Hospitality）
- 环境（Ambience，对应 Ambience#Sanitary）

每个属性独立做四分类：`absent`（未提及）、`negative`（负面）、`neutral`（中性）、`positive`（正面）。因此模型对每条评论输出 3×4=12 个概率。

数据是通过转换脚本得到的 ASAP_task6 划分：

| 用途 | 数量 |
|---|---|
| 训练集 | 36,850 条评论 |
| 验证集（dev） | 4,940 条评论 |
| 测试集 | 4,940 条评论 |

训练方式：

- 模型是 `bert-base-chinese` 编码器（hidden size 768）加一个线性分类头，输出 768→12 维 logits，再 reshape 为 3×4；三个属性共享编码器，但各自有四个类别的输出。
- 训练 3 个 epoch，batch size=32，最大长度 128，优化器 AdamW，学习率 2e-5，损失函数为三个属性交叉熵的平均值；共 3456 个 optimizer update，在 MUSA 上训练。
- 每个 epoch 结束后在测试集上计算各属性 Macro-F1。虽然数据中有 dev 4940 条，本次**没有用 dev 做超参数选择**，也没有训练多组超参；3 个 epoch 是固定设置。因此第三部分主要证明训练过程在改善，而不是多轮调参对比。
- Macro-F1 是四个类别 F1 的算术平均；它对少数类更敏感，比总体准确率更能暴露类别不平衡问题。

<!--CELL-->

### 3.2 训练过程图讲解

#### 图 3-1 Task 6 训练损失

![Task 6 training loss](figs/phase2_report/task6_training_loss.png)

- **图的参数**：横轴是 optimizer update，纵轴是交叉熵损失；灰色细线是日志每 100 个 update 记录一次的单 batch loss，蓝色粗线是 3 点滑动平均；两条竖向虚线标出 epoch 边界（约 1152、2304 步，总步数 3456）。
- **图中内容**：从图中看，记录到的单 batch 损失从约 0.7 起步，早期在 0.5~1.05 之间波动（最高约 1.05），随后整体下降；第 3 个 epoch 结束时单 batch 损失约 0.67，滑动平均约 0.70。技术结果中的三个 epoch 平均损失为 0.8186、0.7415、0.6826。
- **结果判断**：训练损失整体趋势是下降的，没有发散，说明 3 个 epoch 的优化有效。单 batch 损失有较多尖峰，这是采样噪声和类别不平衡造成的；因此不能只看某一条日志点，要看整体均值和滑动平均。第 3 个 epoch 仍有波动，但平均损失已经明显低于第 1 个 epoch。

<!--CELL-->

#### 图 3-2 Task 6 各属性 Macro-F1 随 epoch 的变化

![Task 6 macro F1](figs/phase2_report/task6_macro_f1.png)

- **图的参数**：横轴是 epoch（1~3），纵轴是 Macro-F1（四类 F1 的平均），三条曲线分别对应 Food（菜品）、Service（服务）、Ambience（环境）。
- **图中内容**：菜品从 0.4321 提升到 0.4613，再到 0.4750；服务从 0.5380 提升到 0.5511，再到 0.5525；环境从 0.5517 提升到 0.5643，再到 0.5659。三条曲线都随 epoch 上升，第 2 个 epoch 后提升变缓。
- **结果判断**：训练确实带来了性能提升，三个属性都在变好；但整体 Macro-F1 绝对值不高，最终只有约 0.475/0.553/0.566，其中菜品最弱。第 2 个 epoch 后改善幅度明显变小，说明仅靠继续训练 3 轮的收益已经有限；进一步提升可能需要改模型、处理类别不平衡或重新调参，而不是简单增加 epoch。

<!--CELL-->

#### 图 3-3 Task 6 最终 epoch 的混淆矩阵

![Task 6 confusion matrices](figs/phase2_report/task6_confusion_matrices.png)

- **图的参数**：三个面板分别是菜品、服务、环境的测试集混淆矩阵；横轴是模型预测标签，纵轴是真实标签；标签顺序为 `absent, negative, neutral, positive`；格子里的数字是样本数，颜色越深表示该格计数越多；每个面板的标题给出了该属性的最终 Macro-F1（菜品 0.475、服务 0.553、环境 0.566）。
- **图中内容**（第 3 个 epoch，测试集每个属性 4940 条）：
  - 菜品：`absent` 真实样本有 261 条，但只有 25 条被预测为 `absent`，recall 约 9.6%，该类 F1 只有约 0.157；`neutral` 的 recall 约 46.8%；`positive` 的 recall 约 81.8%，F1 约 0.733。
  - 服务：`absent` 的 recall 约 75.1%，`positive` 约 64.7%，`neutral` 只有约 21.6%（F1 约 0.278）。
  - 环境：`absent` 的 recall 约 93.4%，`positive` 约 58.7%，但 `neutral` 的 recall 约 22.1%，`negative` 约 32.4%。
- **结果判断**：模型对多数类（尤其是 `absent` 和 `positive`）有一定识别能力，但对少数类和 `neutral` 的识别明显不足。三个属性的类别分布偏斜也很明显：例如菜品测试集中 `positive` 有 2556 条、`absent` 只有 261 条；服务 `absent` 有 2137 条；环境 `absent` 有 3307 条。Macro-F1 把四个类同等看待，所以这些少数类的错误会显著拉低成绩。可以说模型“学到了部分规律，但类别不平衡和中性类判别仍是瓶颈”。

<!--CELL-->

#### 图 3-4 Task 6 每个 epoch 的训练时间与吞吐

![Task 6 epoch time](figs/phase2_report/task6_epoch_time.png)

- **图的参数**：左图横轴是 epoch，纵轴是秒，蓝色为训练耗时、橙色为测试集评估耗时；右图横轴是 epoch，纵轴是训练吞吐（samples per second）。
- **图中内容**：三个 epoch 的训练时间分别约 477.6、468.4、469.1 秒，测试评估均为约 13.3 秒；训练吞吐约 77、79、79 samples/s。整体训练时间 1415 秒，与 `technical.seconds` 一致。
- **结果判断**：训练时间较稳定，第 1 个 epoch 略慢，后续略快，可能是第一轮的数据/显存预热造成的。没有出现随时间明显变慢的情况，说明训练过程比较稳定。需要说明：现有日志没有记录 Task 6 的峰值显存或 GPU 利用率，因此这张图只反映时间和吞吐。

<!--CELL-->

#### 图 3-5 Task 6 epoch 级总览（平均 Macro-F1 与平均损失）

![Task 6 epoch overview](figs/phase2_report/task6_tuning_overview.png)

- **图的参数**：横轴是 epoch；左侧绿色纵轴是三个属性 Macro-F1 的平均值，右侧橙色纵轴是三个属性训练损失的平均值（mean loss）。
- **图中内容**：平均 Macro-F1 从第 1 轮的 0.5073 升到第 2 轮的 0.5256，再到第 3 轮的 0.5311；平均训练损失从 0.8186 降到 0.7415，再降到 0.6826。
- **结果判断**：损失下降和 Macro-F1 上升方向一致，说明训练有效，且第 3 轮仍未出现明显过拟合迹象。不过，平均 Macro-F1 约 0.53，提升幅度和绝对水平都不高；这里展示的是同一个固定配置在 3 个 epoch 上的变化，不是多组超参数调参。若要满足“多轮调参”的展示，需要另做不同学习率/epoch 等配置的实验。

<!--CELL-->

### 3.3 Task 6 小结

- 训练过程正常：3 个 epoch 的训练损失下降，三个属性的 Macro-F1 均提升；最终 Macro-F1 为菜品 0.4750、服务 0.5525、环境 0.5659，平均约 0.5311。
- 主要问题：整体性能仍是轻量基线水平；菜品属性最弱；混淆矩阵显示 `absent` 和 `neutral` 等类别存在严重混淆，类别分布不平衡是重要原因。
- 实验设计上的局限：只训练了一组固定配置（lr=2e-5、3 epochs），没有用 dev 做超参数选择，也没有多组超参数或消融对比；因此图中的 F1/loss 主要证明“训练在提升”，不能当作“多轮调参”的证据。
- 后续改进方向：可以尝试按属性调整类别权重/采样策略、对中性类和 absent 类做更细的错误分析，或比较不同学习率/epoch 配置，并补充逐 epoch 的 dev 验证。

<!--CELL-->

## 四、网页可视化的实现

### 4.1 实训环境中的 Gradio：障碍与尝试

Task 6 训练完成后，模型文件（encoder + 分类头）和推理代码都在实训容器内。最自然的思路是用 Gradio 给模型加一个网页界面：程序里使用 `gr.Interface`，输入一条评论，输出三个属性的四分类概率。相关代码已经写在 `web/app_task6.py`，它使用三个 `gr.Label` 作为输出，并在 `launch()` 中监听 `0.0.0.0:7860`。

但在实训容器里，这个 Gradio 页面无法作为验收时可直接访问的网页使用，主要原因有两个：

1. **平台只提供 Jupyter 的访问入口，没有把 7860 端口映射出来。** Gradio 启动后会在容器内部的 7860 端口监听，打印的 `http://127.0.0.1:7860` 只能在容器内部访问；从平台页面上拿不到一个可供外部访问的 7860 端口号或端口映射入口，所以外部浏览器打不开。
2. **容器没有公网环境，`share=True` 也无法建立公网链接。** Gradio 的分享模式需要下载并启动 `frpc` 建立隧道，而实训容器没有对外的公网下载/连接条件，因此无法生成可用的 `gradio.live` 链接。即使 Gradio 代码本身能写出来，验收时也没有稳定的公开页面可展示。

需要强调：这不是模型或 Gradio 代码写错了，而是**托管容器的网络/端口限制**。因此我们保留了 Gradio 代码，同时改用 Jupyter 已有的访问入口实现同样功能。

<!--CELL-->

### 4.2 基于 Jupyter 的实现：同源页面 + 内核 WebSocket

Jupyter 方案的核心思想是：**不新开端口，直接使用平台已经暴露的 Jupyter 服务**。具体有两层实现：

1. **Notebook 内交互**：`web/demo_task6.ipynb` 中先用代码加载 Task 6 模型并定义 `exa_predict(text)`，然后用 `ipywidgets.Textarea`、`Button` 和 `Output`，把预测结果用 HTML 概率条显示在 notebook 输出里。打开 notebook 运行即可交互。
2. **独立网页**：`web/index.html` 是一个完整的 HTML 前端，采用和 JupyterLab 同源的地址访问；页面通过 Jupyter 的内核接口调用同一个模型。配合 `web/boot_task6.py` 使用。

`index.html` 的关键机制是：

- 页面先请求 `/api/kernels` 找到正在运行的 kernel（如果没有则通过 `/api/kernelspecs` 创建一个）；
- 用 `new WebSocket(.../api/kernels/<kernel_id>/channels)` 连接到该 kernel 的 Jupyter 消息通道；
- 从 Jupyter 的 `/files/student/work/web/boot_task6.py` 读取启动脚本并执行；脚本在 kernel 中加载 `bert-base-chinese` 和已训练的 `checkpoint.pt`，定义 `exa_predict(text)`；
- 用户点击“预测”时，页面把一段 Python 代码发送到 kernel，执行 `exa_predict(text)`，把结果以 `RESULT::` 开头的 JSON 打印出来；前端解析后，将三个属性、四个标签的概率用彩色条形图渲染。

前端连接内核的核心代码可以概括为：

```javascript
const r = await fetch("/api/kernels", {cache: "no-store"});
const kernels = await r.json();
const ws = new WebSocket(
  (location.protocol === "https:" ? "wss" : "ws") + "://" + location.host +
  "/api/kernels/" + kernels[0].id + "/channels?session_id=" + sessionId
);
```

因此，浏览器和 Jupyter 是**同源**的：页面本身由 Jupyter 服务提供，HTTP 请求和 WebSocket 都走同一个已经可用的 Jupyter 入口；模型文件在容器文件系统中，kernel 直接在 MUSA 上推理。整个过程不需要新端口、不需要公网、不需要 Gradio 的服务进程，因此能够正常运行。打开 Jupyter 服务下的 `/files/student/work/web/index.html` 即可使用；也可以先运行 `demo_task6.ipynb` 的前两个单元格再打开网页，页面会复用它的 kernel。

<!--CELL-->

### 4.3 在本机环境重新实现 Gradio

既然实训容器的限制在于“不能把 7860 端口暴露出去”，而本机浏览器访问本机的 7860 没有这个限制，我们就将训练好的 Task 6 权重导出到本机，用本地 Python 和 CPU 重新实现 Gradio。具体过程是：

1. **导出训练好的模型**：从实训环境的 `/data/student/work/runs/part2/task6-01/bert/checkpoint.pt` 只取出 `state["model"]`，丢弃优化器状态；把 encoder 以 Hugging Face 格式保存为 `model/bert/`，分类头保存为 `model/head.pt`，并连同 tokenizer/config 一起导出。导出时在远程环境内部用固定文本对比，`max_abs_diff=0.0`，top1 全部一致。
2. **创建本地虚拟环境**：在项目目录建立 `.venv`，Python 3.12.8，安装 CPU 版 PyTorch 2.6.0+cpu、transformers 4.49.0、Gradio 5.16.2。
3. **改写本地 Gradio 应用**：`app_task6_local.py` 使用本地模型路径和 CPU 推理，不再导入 `torch_musa`；输入一条评论，输出三个属性的概率。修复了 Gradio 回调“需要 3 个输出但返回 1 个字典”的问题，改为返回三个组件对应的结果。
4. **启动与验证**：双击 `run.bat`，或运行 `.venv\Scripts\python.exe app_task6_local.py`；浏览器打开 `http://127.0.0.1:7860`。页面成功显示，且可以交互。输入“菜很好吃，但是上菜太慢了，环境一般。”时，结果为：菜品 positive 54%、服务 absent 65%、环境 neutral 83%，与远程参考一致。
5. **一致性测试**：用 8 条固定文本比较本地与远程导出的参考概率，最大概率差为 4.94e-5，所有属性的 top1 标签完全一致（差异来自本地与远程 PyTorch/Transformers 版本不同）；空输入、超长文本截断、特殊符号的边界测试也通过。
6. **局域网模式**：如果希望其他设备在同一局域网内访问，可运行 `run_lan.bat`，它把服务绑定到 `0.0.0.0:7860`，再用本机局域网 IPv4 访问。公网 `share=True` 这条路在本机仍然会被 Windows Defender 对 `frpc` 的拦截挡住（`PUA:Win32/FRProxy`），因此没有作为主要演示方式；本机 7860 页面已经满足展示要求。

本机启动命令示例：

```bat
cd C:\Users\Lenovo\Desktop\人工智能实训\阶段二_本地Gradio
.\.venv\Scripts\python.exe app_task6_local.py
```

![Local Gradio screenshot](figs/phase2_report/task6_local_gradio.png)

*图 4-1 本机 Gradio 页面示例：输入门店评论后，三个属性分别给出四分类概率；图中示例为菜品 positive 54%、服务 absent 65%、环境 neutral 83%。*

本机方案能成功的关键是：**使用自己可控的本地端口，不再依赖实训平台的端口映射**；同时，模型训练仍在远程 MUSA 完成，本地只做单条文本的 CPU 推理，足以支撑网页演示。为证明本地页面用的确实是同一个模型，除了上面的概率一致性测试外，也将远程导出时的参考输出与本地输出逐条核对，top1 全部一致。

<!--CELL-->

### 4.4 三种实现方式的对比

| 方式 | 运行位置 | 访问方式 | 主要障碍 | 结果 |
|---|---|---|---|---|
| 实训环境中的 Gradio | 实训容器 | 容器内 7860 | 平台只暴露 Jupyter，没有 7860 的公网端口映射；容器无公网，`share=True` 无法建立隧道 | 代码保留，但不能作为验收时的可访问网页 |
| Jupyter 同源页面 | 实训容器 | Jupyter 服务地址下的 `/files/student/work/web/index.html` | 无额外端口、无需公网 | 可以正常访问，支持输入评论并显示概率条 |
| 本机 Gradio | 本机 Windows | `http://127.0.0.1:7860`（或局域网 IP） | 无平台端口限制；公网分享受本机安全软件限制 | 成功运行并完成截图和一致性验证 |

结论：阶段二的网页可视化最终采用了 **Jupyter 同源实现**作为实训环境内的交互入口，同时用 **本机 Gradio 实现**提供标准的 Gradio 演示页面。两者的模型权重来自同一个 Task 6 checkpoint，输出结果已经核对一致。这个经历也说明，在算力/环境受限的实训容器中，除了直接暴露一个 Gradio 服务之外，还可以利用平台已有的 Jupyter 同源通道完成交互可视化。
