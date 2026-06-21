# 环境对齐审计:原版 PyTorch(pure_rl_meta_guided) vs JAX 重写(feat/env-100pct-strict)

> 自动化审计:11 子系统 × 对抗复核,55 agents。确认不对齐 32 处。生成于 2026-06-17。

## 总览

两版 env 确实没对齐，且不止一处会直接造成"画面不一样"。最致命的是 arena_size 双值漂移（PyTorch 实跑 18，JAX spawn 用 10），它让整张迷宫的尺度/拓扑/自由空间/障碍分布全错，并连带导致 JAX 渲染脚本用 18 当画布、墙体却按 10 生成而"缩在中间"——这是用户看到的画面不一致的头号根因。第二大根因是 LiDAR/OGM 坐标系约定不同：PyTorch 是世界轴对齐、机器人居中的占据图，JAX 因"测距加 +yaw、栅格化又只用本地角"产出随朝向旋转的 egocentric OGM，机器人一转弯整张占据图就跟着转。其余多为 reward/行为层差异（target 不计入碰撞/discomfort/future、preference shaping 等），影响训练与轨迹但不直接画到像素。

## 一、会造成渲染/视觉差异的不对齐(最优先)

### 1. [HIGH] arena_size 全局尺度基准（墙体/自由空间布局的根因）

- **原版**:运行值 arena_size=18（config.py:59 sim.arena_size=18 → crowd_sim.py:110 → crowd_sim_following.py:147，行尾 `# 10` 为过时错误注释）。10 面墙、3 个自由空间矩形全部以 ±18 定位。
- **JAX**:运行值 arena_size=10（jax_polygons.py:81 SpawnConfig.arena_size=10.0，crowd_follow_env.py:125 _POLY_SPAWN_CFG=SpawnConfig() 无 override）。env 自己的 EnvConfig.arena_size=18 只用于 LiDAR/ORCA 边距，不传给 spawn。docstring 误称 arena=10 匹配 paper，实为被那条过时注释误导。
- **为何视觉不同**:墙体坐标 ∝ arena，但走廊参数(main_h∈[18,22]、upper_w∈[14,18]、lower_w∈[20,24]、lower_x∈[-14,-10])两侧相同且与 arena 解耦。PyTorch 竞技场 ~36×36 对称方框；JAX 缩成约 x∈[-12,10]/y∈[-10,10] 非对称框，主走廊横宽从 18~22m 塌缩到 2~6m（窄 3~10 倍），且 arena=10<upper_w/主区半高，出现零宽/零高退化墙（如 wall_3 ymin==ymax、wall_6 xmin==xmax），拓扑被破坏。同样 2-4m 的箱子被塞进尺寸与比例都不对的房间。渲染必然是两张完全不同的迷宫。
- **修复方向**:把 JAX 的 SpawnConfig.arena_size 改为 18（或让 _POLY_SPAWN_CFG 从 EnvConfig.arena_size 取值），并删除/修正 PyTorch crowd_sim_following.py:147 行尾误导性的 `# 10` 注释与 JAX 那两处声称 arena=10 匹配 paper 的 docstring。

### 2. [HIGH] 渲染画布尺度与障碍生成尺度不一致（arena 双值在渲染层的直接表现）

- **原版**:draw_static_obstacles 障碍与画布同尺度（障碍按 arena=18 生成，绘制上下文一致）。
- **JAX**:visualize_rollout.py:109 取 EnvConfig.arena_size=18 当画布尺度，但墙体/障碍是用 SpawnConfig.arena_size=10 生成的。
- **为何视觉不同**:画布按 18 画，几何按 10 生成，直观上迷宫缩在画面正中一小块、与画布边界不吻合。是 arena 双值（env=18/spawn=10）在渲染层的直接症状。注：复核对此条 PyTorch 侧画布数值（实为 ±26）与几何细节有修正，但'JAX 画布与障碍尺度不一致'这一根因（=arena_size 漂移）成立且确会造成两版画面占比/位置不同。
- **修复方向**:根因修复同上（统一 arena_size=18 用于 spawn）。修好 arena 后画布与几何自然一致；如需也可显式让画布尺度跟随真实生成几何的包围盒。

### 3. [HIGH] OGM/LiDAR 坐标系：世界轴对齐 vs 随朝向旋转(egocentric)

- **原版**:generate_scan 用固定世界角 linspace(0,2π) 不加 robot.theta（lidar_sensor.py:73-78，注释 'NO robot orientation - fixed world coordinates'），栅格化端点也用同一世界角落到 origin=robot-grid/2 的世界轴栅格（:313-329）→ 世界轴对齐、机器人居中的 OGM。
- **JAX**:simulate_scan 沿 angles_world=angles_local+robot_yaw 测距（lidar.py:70-71），但 rasterize_ogm/rasterize_filtered_ogm 用 make_angles（=本地角，不加 yaw）放端点（lidar.py:104-107,157,182-183）→ 把命中放到本体角，整图相对世界旋转 -robot_yaw，得到随朝向旋转的 egocentric OGM。robot_yaw 每步 arctan2(vy,vx) 更新且 reset 随机（crowd_follow_env.py:397,901）。
- **为何视觉不同**:local_ogm 是唯一喂给策略 CNN 的 LiDAR 产物，也用于 OGM 可视化；CNN 非旋转不变。同一场景下 JAX 的占据栅格会整体随机器人航向旋转（机器人一转弯，同一面墙在 OGM 里就扫一圈），PyTorch 固定朝世界北。两版 OGM 处于不同参考系，渲染/观测都明显不同。
- **修复方向**:二选一保证 scan 角与栅格角一致：要么在 simulate_scan 去掉 +robot_yaw（变世界系，对齐 PyTorch），要么在 rasterize_* 角度里也加 +robot_yaw。需先确定哪个才是设计/论文意图（变量名 local_ogm 暗示本想要本体系，但 PyTorch 是世界系）。注意现有单测全用 yaw=0 故测不出。

### 4. [HIGH] 机器人撞进 target 是否终止 episode

- **原版**:target_human 被 append 进 self.humans（crowd_sim_following.py:471-472），human 碰撞循环（:979-987）含 target，撞进 target→HumanCollision、done=True、reward=collision_penalty，并传播 done（:858-861）。
- **JAX**:target_xy 与 human_xy 是分离字段，human_collision 只遍历 human_xy（crowd_follow_env.py:826-832），无 robot-vs-target 碰撞终止；follow_distance_min=0.4（:68 注释 'collision with target'）声明但全仓未使用。仅 target_lost(dist>4.5) 终止。
- **为何视觉不同**:PyTorch 里靠近/接触 target 的回合会提前中断；JAX 里同样的接触继续推进、机器人可与 target 圆叠在一起。改变 target 附近哪些轨迹会终止 → rollout/render 在 target 周边明显不同。
- **修复方向**:在 JAX env_step 加一条 robot-vs-target 碰撞终止（用已悬挂的 follow_distance_min 或半径和阈值），与 box/human/target_lost 一起 OR 进 collision。

### 5. [HIGH] spatial_edges 是否包含被跟随者(target)

- **原版**:target_human=self.humans[0] 是 40 人群体之一，spatial_edges 含 target 那一行，target_human_traj 再复制该行（crowd_sim_following.py:472,477,658,662）→ target 同时在 crowd 与 target_traj。
- **JAX**:target 与 M 个 human 完全分离（EnvState.target_xy/target_vel，crowd_follow_env.py:166-173），spatial_edges 只由 state.human_xy 构成（:645-648），target 从不进入 crowd。有效 crowd 人数 40（human_valid=arange(45)<40）。
- **为何视觉不同**:策略看到的人群组成不同（JAX crowd 永远不含被跟随者，PyTorch 含）。transformer 对'人群中是否含被跟随者'的注意力不同，进而改变机器人轨迹与渲染出来的群体/跟随画面。复核确认结构性差异成立（note 里'45 不含 target'数字略有偏差，有效人数实为 40）。
- **修复方向**:若要严格对齐 PyTorch，需把 target 也作为 crowd 的一行放入 spatial_edges（并保持 target_human_traj 复制该行的语义），或在对比时明确接受此结构差异。

### 6. [LOW] leg(行人两腿)朝向来源

- **原版**:腿轴垂直于 human.theta（lidar_sensor.py:368-374），holonomic human 的 theta 是 spawn 时的随机值（crowd_sim_following.py:470,515 uniform(-π,π)），step 永不更新 theta（agent.py:177-179）→ 固定随机朝向，与运动方向解耦。
- **JAX**:_human_theta 由速度推导 arctan2(vy,vx)，静止回退到 goal 方向（crowd_follow_env.py:501-515）→ 腿轴随行进方向。
- **为何视觉不同**:leg_radius=0.05、separation=0.15、偏移公式两侧逐字相同，只有 theta 来源不同。两条腿绕人中心旋转，单腿端点最大位移 ~0.075m，改变 LiDAR 射线擦到哪条腿、返回距离与腿级可视化位置。属真实但较小的可见/观测差异。
- **修复方向**:若要复现 PyTorch，需给每个 human 维护一个 spawn 时的随机 theta（reset 时一次性全局旋转偏置），腿轴用该随机 theta 而非速度方向。

### 7. [MEDIUM] 内部障碍 spawn 避碰：精确多边形距离 vs 旋转框 AABB 膨胀

- **原版**:obstacle.distance(existing)<1.5，shapely 精确旋转多边形-多边形距离；while True 无界重采样，必放满 4+4+2=10 个（crowd_sim_following.py:199-216 等）。
- **JAX**:_aabb_min_distance：把旋转候选框的 AABB 四周外扩 1.5 判 overlap（'conservative lower bound'），max_resample=32 有界，32 次全碰则该 slot 保持 valid=False（jax_polygons.py:412-421,468-497）。
- **为何视觉不同**:旋转 45° 的箱子 AABB 比真实多边形大 ~√2 倍，JAX 更保守地拒绝候选 → 箱子分布略有差异、偶发少放一个箱子（valid_polygons<10）。叠加 arena=10 退化自由空间后丢箱风险被放大（尤其下走廊）。两侧本就用不同 RNG 流，故定为 maybe：是'布局不同'的成因之一，量级小于 arena 问题。
- **修复方向**:若追求布局更接近，可在 JAX 用精确旋转矩形间距代替 AABB 近似（或先修 arena 让退化消失，丢箱概率自然降到可接受）。

### 8. [LOW] spatial_edges/target_human_traj 预测段的外推速度来源(差一帧)

- **原版**:const_vel 用 prev_human_pos[:,2:4]（上一帧 generate_ob 记录的真实速度 v_{t-1}），因 calc_reward 先于 generate_ob 形成一帧滞后；位置用当前真值（crowd_sim_following.py:563,567-568,643-644）。
- **JAX**:用同一 post-step state 的 human_vel/target_vel（v_t，无滞后）（crowd_follow_env.py:644-647,669-673,786-789）。时间步 0.25 两侧等价（pred_interval=1 抵消）。
- **为何视觉不同**:t=0 当前相对位置两侧完全相同，仅预测段(t+1..t+5)因速度滞后一帧而整体平移 (v_{t-1}-v_t)·k·dt。PyTorch plot_scenario 会把 const_vel 外推画成半透明预测圆圈（含 target 专属色，crowd_sim_following.py:1181-1192），故预测缓冲圈会轻微偏移；ORCA 平滑故位移小但非零。注：JAX 的两个可视化脚本不画 future_traj，故仅当对比 PyTorch 预测圆圈或观测里的预测段时可见。
- **修复方向**:对齐两侧速度时相：JAX 改用上一帧速度做 const_vel 外推（或接受此一帧差，因 ORCA 下数值接近）。

## 二、影响训练/行为(不一定直接看得出)

### [HIGH] target 不计入 collision/discomfort/future 惩罚

PyTorch 中 target=humans[0]，贴目标过近会吃 discomfort/future/human_collision 惩罚；JAX 中 target 与 human 分离，三类惩罚都不含 target，只有 follow_distance_max=4.5 的'丢失'硬约束。会改变学到的最近跟随距离（JAX 可无惩罚贴更近，仅靠 dense 距离误差项软牵引）。正常跟随距离(1.5~3m)下两版都不触发，差异只在机器人极贴近目标(中心距<~0.75m)或侵入目标预测轨迹时显现。visual_impact=maybe（取决于策略是否利用这个空子）。

### [HIGH] 额外 potential-based preference shaping(权重 1.0)

被审计的 PyTorch pure_rl_meta_guided 分支该 shaping 被注释、非终态 reward 从 0 起、preference 仅靠 KL 蒸馏学（crowd_sim_following.py:1009-1014）；JAX reward 含 reward_potential=w·(Φ(s')-Φ(s))，Φ=-|target_dist-desired|，train.py:87 CLI 默认 w=1.0 且 stage-2 路径未重置为 0（crowd_follow_env.py:882-883,889）。属有意的 V14.2 升级(intended=true)。修正：1.0 的是差分式 telescoping potential（对最优策略理论中性），绝对值式 -w·|d-pref| 默认 0.0；EnvConfig dataclass 默认与注释均指 stage-2 应设 0，属操作者沿用 CLI 默认 1.0 才发散的 footgun。影响跟随距离/轨迹，visual_impact=maybe。

### [MEDIUM] future-traj 碰撞判定半径用哪个 human 半径

PyTorch future-traj 用固定 config.humans.radius=0.2 → 判定圈 0.3+0.2=0.5m（原版已知 quirk，与其 live 碰撞用真实 U(0.3,0.4) 内部不一致）；JAX '修正'为真实 human_radius_arr~U(0.3,0.4) → 0.6~0.7m per-human（crowd_sim_following.py:1039,1055 vs crowd_follow_env.py:872,828）。JAX future 惩罚区大 0.1~0.2m，更早/更频触发，改变 dense reward。不渲染(visual_impact=no)。

### [MEDIUM] future-traj 缺少 sensor-range 可见性掩码

PyTorch 把不可见(超 5m sensor_range，FOV=360° 是 no-op)的人未来位置设 30、速度设 0，永不触发 future 惩罚（crowd_sim_following.py:623-624 + crowd_sim.py:475-490）；JAX reward_future 只用 human_valid，无 in-range gate（in_range 仅用于 observation），所有 valid 人都参与（crowd_follow_env.py:867-879）。JAX future 惩罚明显更密。修正：应表述为 sensor-range 掩码而非 FOV。不渲染(visual_impact=no)。

### [LOW] future-traj 外推速度来源差一帧

PyTorch const_vel 用上一帧记录速度(一步滞后)，JAX 用当前 post-step 速度。ORCA 下逐帧速度变化小，数值接近但非逐位一致，影响 future 项边际触发。同根因也作用于 spatial_edges/target_traj 预测段（后者有可见分支，已列入渲染类）。纯 reward 影响时不渲染。

### [MEDIUM] spatial_edges 行数 max_human_num 45 vs 40(/训练时30)

PyTorch max_human_num=human_num+human_num_range=40（训练脚本 train.py:107 还覆写 human_num=30，故真实形状 (30,12) 或 (40,12)），从不产生 45；JAX 硬编码 45 → (45,12)，多出的行 valid=False、填 15.0、argsort 到末尾，永不对应被渲染的人。intended_per_portscope=true 但 PORT_SCOPE 自相矛盾(line 12 写 45、line 38 写 40)。做权重迁移/逐元素 diff-test 时形状不匹配。不渲染(visual_impact=no)。

### [LOW] collision-type info 标签顺序

PyTorch 用优先级 elif 链只产出一个 episode_info(lost_target>obstacle>human>timeout)；JAX 把三类碰撞作为独立布尔暴露。但 reward 值与 done 完全一致，且 JAX eval.py:93-102 下游重新施加了与 PyTorch 相同的优先级 → 最终 TLR/OCR/HCR/SR 指标也一致。纯 metrics/logging 表示差异，复核判 not-misaligned。不渲染。

## 三、有意的简化 / 实为已对齐(非 bug)

- 障碍几何后端 shapely → 纯 JAX 多边形(padded 顶点张量 + 自写 ray-segment/SDF/AABB)：shapely 不可 vmap/jit，是必要且忠实的移植；运行时机器人-障碍碰撞/距离两侧都用精确多边形 SDF，仅 spawn 期障碍-障碍间距用 AABB 近似(已单列)。复核判 not-misaligned(intended)。
- 内部障碍由'轴对齐 box'升级为真·旋转矩形：PORT_SCOPE 第1/4条曾写'轴对齐 box only'，feat/env-100pct-strict 已把它升级为绕中心旋转、角度 U(0,2π) 的旋转矩形，与原版一致——现已对齐，PORT_SCOPE.md 那条是旧状态。
- 内部障碍数量与三分区(main/upper-right/lower=4/4/2)、边长 U(2,4) 独立采样、整场随机旋转(0-2π, CCW 绕原点)、墙厚 0.3、墙体代数模板与随机参数范围(main_h/upper_w/lower_w/lower_x)、自由空间三矩形公式：全部逐项对齐(差异只在代入的 arena 值)。
- 重采样从 while True 无界改为 max_resample=32 有界 scan(jit 友好)：正常 arena=18 参数下 32 次基本必成功；复核确认此上界本身在正确参数下属可接受近似，真正危害来自 arena 漂移而非上界。
- 额外 dense distance penalty -w·|d-pref|：JAX 有此项但 train.py 默认 dense_distance_weight=0.0(禁用)，默认行为=无此项=与原版一致，属 V14.2 可选增强。
- CMDP/距离 cost C_t(拉格朗日约束)：PyTorch 仓库有完整 CMDP 机制但被审计的 pure_rl_meta_guided 分支未启用(死代码，train.py 用 plain PPO_MetaGuided)，JAX 同样不实现 cost，与活动分支一致。
- robot/human holonomic Euler 积分(x+=v·dt, dt=0.25)、v_pref L2 截断(=1.2)、reward 时序(pre-step state)、success/timeout(197 步)、碰撞惩罚 -20、success_reward 25、target_lost 阈值 4.5、discomfort 公式与系数、live human 碰撞半径、obstacle 碰撞几何、robot_node/temporal_edges 观测：均逐项对齐(PORT_SCOPE 表里 success=+10、humans.radius=0.2 等为过期值，实际两侧已一致)。

## 四、最可能导致两版渲染不一致的 TOP 嫌疑点(有序)

1. arena_size 双值漂移(PyTorch 实跑 18 vs JAX spawn 用 10)——整张迷宫尺度/拓扑/自由空间/障碍分布全错，是画面不一致的头号根因
2. JAX 渲染脚本用 EnvConfig.arena_size=18 当画布、但墙体按 SpawnConfig=10 生成 → 迷宫缩在画面正中(arena 漂移在渲染层的直接表现)
3. OGM/LiDAR 坐标系不同：PyTorch 世界轴对齐 vs JAX 随朝向旋转的 egocentric OGM(测距加 +yaw、栅格化只用本地角)——机器人转弯时整张占据图跟着转
4. 机器人撞进 target 是否终止：PyTorch 终止+惩罚、JAX 不终止可叠加——改变 target 附近哪些轨迹会终止，rollout/render 在目标周边明显不同
5. spatial_edges 是否含被跟随者：PyTorch crowd 含 target、JAX 不含——策略注意力与机器人轨迹/群体画面不同
6. 内部障碍 spawn 避碰(精确多边形 vs 旋转框 AABB)+ 有界重采样——箱子分布略有差异、偶发少一个箱子(arena 漂移下被放大)
7. leg 朝向来源(固定随机 theta vs 速度方向)——LiDAR 腿级位置最大偏移 ~0.075m，影响射线擦腿与腿级可视化
8. spatial_edges/target_traj 预测段外推速度差一帧——PyTorch 预测圆圈渲染会轻微偏移(JAX 脚本不画 future，仅在对比预测段时可见)