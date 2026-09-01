# CP2K ↔ VASP Toolkit Pro (Comprehensive Edition)

专为计算材料学、凝聚态物理、固态电池电化学储能体系与固体电解质研发打造的高性能、科研级结构处理与分子动力学（AIMD）/ 量子化学全流程后处理分析平台。

---

## 目录结构与模块架构

项目采用 PyQt6 架构进行视图与业务计算内核解耦：

```text
CompPost/
│── main_app.py                      # 统一程序主入口 (8大路由分发器与 Nord 科研主题引擎)
│── core_utils.py                    # 核心工具层：大数据流式 I/O 检索、ASE 通用读取器与空间群解析
│── views/                           # 业务视图交互层
│   ├── view_trajectory.py           # 1. CP2K ↔ POSCAR 轨迹与结构分析
│   ├── view_freeze_defect.py        # 2. 超胞扩胞、空间固定与缺陷工程
│   ├── view_bvel.py                 # 3. BVEL 离子迁移势能面前处理
│   ├── view_aimd.py                 # 4. AIMD 输运动力学分析 (MSD/VDOS/Haven)
│   ├── view_pdos.py                 # 5. SpinLab 自旋 PDOS 与费米/带中心对齐
│   ├── view_hop_track.py            # 6. 离子跃迁计数器与格位网络分析
│   ├── view_poly_strain.py          # 7. 动态多面体体积、配位应变与距离映射
│   └── view_settings.py             # 8. 全局窗口主题与科研字体渲染引擎
│── aimd/                            # AIMD 输运底层计算包 (MSD/VACF/VDOS/FEL/Plots)
│   ├── dialogs.py                   # 数据导出与叠加态设置弹窗
│   ├── mod_main.py                  # AIMD 模块主视窗控件布局与数据联动
│   ├── plots.py                     # Matplotlib 2D/3D 专业绘图引擎
│   └── worker.py                    # 多线程动力学参数与张量计算核心
└── traj/                            # 结构微观分析包 (单原子 RDF/配位键角/多面体切割)
    ├── tab1_rdf.py                  # 单原子径向分布函数分析
    ├── tab2_coord.py                # 配位数、键长/键角与畸变指数分析
    └── tab3_extract.py              # 多面体团簇切割与导出引擎

```

---

## 8 大核心功能模块详解与物理意义

### 1. CP2K ↔ POSCAR 轨迹与结构转换 (`Mod2_TrajExtract`)

* **核心功能**：
* 解析 CP2K `.xyz` + `.cell/.out` 轨迹，快速抽取指定时间步的瞬时构型并导出为标准 VASP `POSCAR`。
* 采用 NumPy 广播与向量化技术，极速导出全轨迹的 `XDATCAR` 动画。
* 内置结构分析套件（单原子 RDF、配位键长/键角分布、多面体团簇切割）。


* **物理意义**：
* 打通 CP2K 与 VASP、Materials Studio、VESTA 的数据链路。
* 解决 CP2K 模拟大体系时的格式壁垒，为后续静态重优化、NEB 势垒计算提供高精度初猜构型。



### 2. 超胞扩胞、空间固定与缺陷工程 (`Mod3_Freeze`)

* **核心功能**：
* 支持 $N_x \times N_y \times N_z$ 三维晶胞扩胞。
* 基于 `spglib` 自动识别空间群（Spacegroup）与晶系对称性。
* 沿 $X/Y/Z$ 轴方向按空间坐标区间或元素种类施加 `Selective dynamics` 冻结标签（或 CP2K `&FIXED_ATOMS` 约束）。
* 随机原子缺失缺陷（Defect Generation）生成与即时语法高亮预览。


* **物理意义**：
* 在构建固-固界面、表面吸附催化模型时快速固定底部衬底框架。
* 模拟非化学计量比化合物、氧空位/阳离子空位及固溶体相变。



### 3. BVEL 离子迁移势能面前处理 (`Mod5_BVEL`)

* **核心功能**：
* 读取 `.cfl` 或 `.cif` 晶体学文件，自动识别框架阳离子/阴离子氧化态（Valence）。
* 根据晶胞各向异性自动估算 $N_x, N_y, N_z$ 网格精度，写入迁移离子（如 $\text{Li}^+$, $\text{Na}^+$）与软势能参数（$D_{\max}$, $\Delta$），一键生成软键价势能面（BVEL）计算控制块。


* **物理意义**：
* 在进行高耗时 DFT 计算前，快速评估全固态电解质与电极材料中载流子的三维本征低阻迁移通道。



### 4. AIMD 输运动力学与热力学形貌分析 (`Mod6_AIMD`)

* **核心功能**：
* 消除跨晶胞周期性边界跳跃（Unwrap）与宿主框架质心漂移（COM Drift Fix）。
* 计算总 MSD 与 $a, b, c$ 晶轴投影分量，拟合自扩散系数 $D$、运动机制指数 $\alpha$ 与剪切粘度 $\eta$。
* 计算集体位移并输出 Haven Ratio（哈文比率 $H_R$）。
* 求解速度自相关函数（VACF）并经离散傅里叶变换（FFT）输出声子态密度（VDOS）。
* 基于宏观序参量构建 2D/3D/1D 自由能景观图（FEL）。


* **物理意义**：
* 全面表征电解质/电极中的离子导电率、晶向各向异性输运瓶颈与热力学亚稳态势阱。



### 5. SpinLab 自旋 PDOS 与费米能级/带中心对齐 (`Mod8_PDOS`)

* **核心功能**：
* 批量解析分波态密度数据，支持按元素、主量子数（$s, p, d, f$）以及各磁量子数轨道子投影进行矩阵筛选。
* 费米能级一键对齐（$E - E_F = 0\text{ eV}$）。
* 自旋密度（$\Delta D = D_\uparrow - D_\downarrow$）、自旋极化率 $P(E)$ 与累积净自旋电子数 $\Delta N(E)$ 求解。
* 交互式 $d$-带中心（Band Center）数值积分，在谱图上同步绘制虚线标注并支持鼠标滚轮缩放数据表格。


* **物理意义**：
* 分析过渡金属-氧（TM-$d$ 与 O-$p$）轨道杂化强弱，追踪电荷转移、磁矩转变与 Jahn-Teller 极化子局域化行为。



### 6. 离子跃迁计数器与格位网络分析 (`Mod9_HopTrack`)

* **核心功能**：
* 自动聚类稳态格位网络，跟踪载流子在各个稳态格点间的驻留与迁移。
* 引入持久性时间滤波窗（Persistence Filter），剔除晶格热振动产生的“伪跃迁”。
* 输出离子累计跃迁阶梯图、驻留时间概率分布 $P(\tau)$、平均跳跃频率 $\Gamma$ 与跃迁事件流水账明细表。


* **物理意义**：
* 揭示离子扩散的微观跳跃机制，辨析载流子在不同配位格位之间的迁移瓶颈。



### 7. 动态多面体体积、配位应变与距离映射 (`Mod10_PolyStrain`)

* **核心功能**：
* 逐帧提取过渡金属配位多面体顶点，计算瞬时凸包体积 $V(t)$、表面积 $A(t)$、球形度 $\Psi(t)$ 与 Baur 畸变指数 $D(t)$。
* 计算局域体积应变 $\varepsilon_{\text{vol}}(t)$ 与剪切应变 $\eta_{\text{shear}}(t)$。
* 执行晶格呼吸振动模式 FFT 频谱分析。
* 绘制全原子位移距离与多面体体积的关联曲线（$d \sim V$ 曲线），支持全系综散点云与单原子位点透视切换。


* **物理意义**：
* 建立微观配位多面体局域应变与宏观离子长程迁移之间的关联，量化过渡金属聚阴离子骨架的动态“呼吸效应”。



### 8. 全局窗口主题与科研字体引擎 (`Mod7_Settings`)

* **核心功能**：
* 内置 7 套专为高强度科研定制的视窗外观（如 Academic Clean, Ocean Breeze, Nord, Morandi Gray 等）。
* 自定义界面全局基础字体与字号，平滑所有视窗联动气场。



---

## 核心计算公式、物理意义与单位换算手册

### 1. 均方位移与晶轴分量（MSD, Mean Squared Displacement）

均方位移是表征移动离子随时间长程扩散能力最核心的物理量。

* **总 MSD 计算公式**：



$$\text{MSD}(t) = \langle \Vert{}\mathbf{r}_i(t) - \mathbf{r}_i(0)\Vert{}^2 \rangle = \frac{1}{N} \sum_{i=1}^{N} \left[ (x_i(t) - x_i(0))^2 + (y_i(t) - y_i(0))^2 + (z_i(t) - z_i(0))^2 \right]$$


* **物理意义**：体系中所有目标移动原子偏离其初始位置的平方位移的系综平均值。


* **注**：$\mathbf{r}_i(t)$ 必须是经过消除周期性边界跳跃（Unwrap）后的绝对直角坐标。$N$ 为目标移动原子的总数。




* **晶轴方向分量（Anisotropic Components）**：



$$\text{MSD}_a(t) = \frac{1}{N} \sum_{i=1}^{N} \left\vert{} (\mathbf{r}_i(t) - \mathbf{r}_i(0)) \cdot \hat{\mathbf{u}}_a \right\vert{}^2, \quad \hat{\mathbf{u}}_a = \frac{\mathbf{a}}{\Vert{}\mathbf{a}\Vert{}}$$


* 其中 $\hat{\mathbf{u}}_a$ 是 $\mathbf{a}$ 轴方向的单位矢量。$\text{MSD}_b(t)$ 和 $\text{MSD}_c(t)$ 的计算依此类推。在正交/斜方晶系中，满足 $\text{MSD}_a + \text{MSD}_b + \text{MSD}_c \approx \text{MSD}_{\text{Total}}$。


* **单位**：$\text{\AA}^2$（平方埃）





---

### 2. 扩散系数与爱因斯坦关系式（Diffusion Coefficient, $D$）

* **爱因斯坦自扩散关系式（Einstein Relation）**：



$$\lim_{t \to \infty} \text{MSD}(t) = 6Dt + C \implies D = \frac{1}{6} \lim_{t \to \infty} \frac{\mathrm{d}}{\mathrm{d}t} \text{MSD}(t)$$


* **代码中的线性拟合与单位换算**：
后台对截断平衡区间的一元一次方程回归 $y = mt + C$ 提取斜率 $m = \frac{\mathrm{d}}{\mathrm{d}t}\text{MSD}(t)$。由于原生数据单位为 $\text{\AA}^2/\text{ps}$，换算为文献常用单位 $\text{cm}^2/\text{s}$ 的系数为 $10^{-4}$：



$$D \, (\text{cm}^2/\text{s}) = \frac{m \, (\text{\AA}^2/\text{ps})}{6} \times 10^{-4}$$


* **单轴一维扩散系数**：

$$D_i \, (\text{cm}^2/\text{s}) = \frac{m_i \, (\text{\AA}^2/\text{ps})}{2} \times 10^{-4} \quad (i = a, b, c)$$


* **运动指数 / 扩散指数（Motion Index, $\alpha$）**：



$$\text{MSD}(t) = B \cdot t^\alpha \implies \ln[\text{MSD}(t)] = \alpha \ln(t) + \ln(B)$$


* $\alpha = 1$：标准**自扩散**（布朗运动）。


* $\alpha < 1$：**亚扩散（Sub-diffusion）**，表明离子受到宿主晶格骨架的强局域束缚（Confined Trapping）。


* $\alpha > 1$：**超扩散（Super-diffusion）**，对应弹道输运或协同弹跳机制。




* **斯托克斯-爱因斯坦粘度（Viscosity, $\eta$）**：

$$\eta = \frac{k_B T}{6 \pi r D} \implies \eta \, (\text{cP}) = \left( \frac{1.38 \times 10^{-23} \cdot T}{6\pi \cdot (1.0 \times 10^{-10}) \cdot (D \times 10^{-4})} \right) \times 10^3$$



---

### 3. 集体扩散系数与哈文比率（Haven Ratio, $H_R$）

定量判断材料中载流子是独立跳跃机制还是多离子协同推挤（Knock-on）跃迁：

* **集体电荷位移与集体扩散系数 $D_\sigma$**：

$$\text{MSD}_{\text{col}}(t) = \frac{1}{N} \left\Vert{} \sum_{i=1}^{N} (\mathbf{r}_i(t) - \mathbf{r}_i(0)) \right\Vert{}^2, \quad D_\sigma = \frac{1}{6} \lim_{t \to \infty} \frac{\mathrm{d}}{\mathrm{d}t} \text{MSD}_{\text{col}}(t)$$


* **Haven Ratio 计算公式**：

$$H_R = \frac{D_{\text{tracer}}}{D_\sigma}$$


* $H_R \approx 1.0$：单离子独立随机跳跃。
* $H_R < 1.0$：多离子协同共运推挤（Correlated / Knock-on 机制）。
* $H_R > 1.0$：反协同碰撞阻滞运动。



---

### 4. 速度自相关函数（VACF）与声子态密度（VDOS）

* **归一化速度自相关函数（Velocity Autocorrelation Function）**：

$$C_v(t) = \frac{\sum_{i=1}^N \langle \mathbf{v}_i(0) \cdot \mathbf{v}_i(t) \rangle}{\sum_{i=1}^N \langle \mathbf{v}_i(0) \cdot \mathbf{v}_i(0) \rangle}$$


* **物理意义**：反映原子失去初始运动记忆的阻尼弛豫过程；穿过零点出现负值表征晶格势阱反弹的“笼效应”（Cage Effect）。


* **声子振动态密度谱（VDOS / Phonon Spectrum）**：

$$\text{VDOS}(\nu) = \int_0^\infty C_v(t) \cdot w(t) \cos(2\pi \nu t) \, \mathrm{d}t$$


* 引入 Hanning 窗函数 $w(t)$ 消除截断噪声；将频率单位自动转换为光谱学常用的波数（$\text{cm}^{-1}$）：

$$\nu \, (\text{cm}^{-1}) = \nu \, (\text{THz}) \times 33.3564$$





---

### 5. 均方根偏差、回转半径与温度因子（RMSD, $R_g$, RMSF, B-factor）

* **均方根偏差（RMSD）**：



$$\text{RMSD}(t) = \sqrt{\text{MSD}(t)} \quad (\text{单位: } \text{\AA}) $$


* **回转半径（Radius of Gyration, $R_g$）**：



$$R_g(t) = \sqrt{\frac{1}{N} \sum_{i=1}^{N} \Vert{}\mathbf{r}_i(t) - \mathbf{r}_{cm}(t)\Vert{}^2} \quad (\text{单位: } \text{\AA}) $$


* **均方根涨落（RMSF）**：



$$\text{RMSF}_i = \sqrt{\frac{1}{M} \sum_{t=1}^{M} \Vert{}\mathbf{r}_i(t) - \bar{\mathbf{r}}_i\Vert{}^2} \quad (\text{单位: } \text{\AA}) $$


* **德拜-瓦勒温度因子（Debye-Waller factor / B-factor）**：



$$B_i = \frac{8\pi^2}{3} \text{RMSF}_i^2 \quad (\text{单位: } \text{\AA}^2) $$



---

### 6. 多面体体积、配位应变张量与 Baur 畸变指数

* **多面体球形度（Sphericity, $\Psi$）**：

$$\Psi(t) = \frac{\pi^{1/3} (6 V(t))^{2/3}}{A(t)}$$


* $V(t)$ 为配位多面体凸包体积（$\text{\AA}^3$），$A(t)$ 为表面积（$\text{\AA}^2$）；$\Psi = 1.0$ 对应理想球体。


* **体积应变率（Volumetric Strain）与剪切应变（Shear Strain）**：

$$\varepsilon_{\text{vol}}(t) = \frac{\bar{V}(t) - V_0}{V_0} \times 100\%, \quad \eta_{\text{shear}}(t) = \frac{\vert{}\bar{V}(t) - V_0\vert{}}{2 V_0} \times 100\%$$


* **Baur 多面体键长畸变指数（$D$）**：

$$D = \frac{1}{N_{\text{bond}}} \sum_{i=1}^{N_{\text{bond}}} \frac{\vert{}d_i - \bar{d}\vert{}}{\bar{d}}$$


* **Robinson 键角方差（Angle Variance, $\sigma^2$）**：

$$\sigma^2 = \frac{1}{N_{\text{angle}} - 1} \sum_{j=1}^{N_{\text{angle}}} (\theta_j - \theta_{\text{ideal}})^2 \quad (\theta_{\text{ideal}} = 90.0^\circ \text{ 或 } 109.47^\circ)$$



---

### 7. 自由能景观图（FEL, Free Energy Landscape）



* **二维玻尔兹曼自由能计算**：



$$\Delta G(X, Y) = -k_B T \ln \left[ \frac{P(X, Y)}{P_{\text{max}}} \right] $$


$$\Delta G(X, Y) \, (\text{eV}) = -8.617333 \times 10^{-5} \times T \times \ln \left[ \frac{P(X, Y)}{P_{\text{max}}} \right] $$


* **一维自由能投影势垒（1D Migration Barrier）**：



$$\Delta G(X) \, (\text{eV}) = -8.617333 \times 10^{-5} \times T \times \ln \left[ \frac{P_{\text{KDE}}(X)}{P_{\text{max}}} \right] $$


* **能量单位换算基准**：



$$E \, (\text{Hartree}) = \frac{E \, (\text{kcal/mol})}{627.509} $$


$$\Delta E \, (\text{eV}) = (E - E_{\text{min}}) \times 27.211386 $$



---

### 8. $d$-带中心能级积分（$d$-Band Center）

在自旋极化态密度分析中表征前线轨道能级位置：

$$\varepsilon_d = \frac{\int_{E_{\min}}^{E_{\max}} E \cdot \rho_d(E) \, \mathrm{d}E}{\int_{E_{\min}}^{E_{\max}} \rho_d(E) \, \mathrm{d}E}$$

* 其中 $\rho_d(E)$ 为指定自旋通道（Spin Up / Down / Total）的投影态密度数值。

---

## 运行环境与安装依赖

本工具完全基于 Python 3 编写，推荐使用 Anaconda 虚拟环境运行：

```bash
# 1. 创建并激活 Python 3.10 环境
conda create -n toolkit python=3.10 -y
conda activate toolkit

# 2. 安装核心 GUI 与基础科学计算库
pip install PyQt6 numpy scipy matplotlib

# 3. 安装晶体结构解析与晶体学支持库 (强烈推荐)
pip install ase pymatgen MDAnalysis spglib

```

---

## 快速启动与操作指引

在项目根目录下执行以下命令启动图形客户端：

```bash
python main_app.py

```

### 常用业务流快速入门

1. **CP2K 轨迹分析与 XDATCAR 导出**：
* 切换至 **Module 1**，点击 `📂 1. Load Trajectory (.xyz)` 载入坐标，点击 `📂 2. Load Lattice (.cell/.out)` 载入晶胞。


* 点击 `💾 Fast Export XDATCAR` 快速导出动画轨迹；点击 `🔍 Coordination, RDF...` 打开结构微观分析子视窗。




2. **AIMD 输运动力学计算**：
* 切换至 **Module 4**，载入轨迹与晶格后，输入正确的 `Time Step dt(fs)`（如 `1.0`）与目标温度 `Temp T(K)`。


* 点击 `⚡ Run Dynamics Analysis` 启动后台多线程求解。


* 在右侧上方查看总 MSD、各晶轴投影分量与线性拟合直线；在下方切换查看 `Velocity Autocorrelation (VACF)`、`Phonon VDOS Spectrum`、`Collective vs Tracer MSD` 以及自由能形貌。




3. **动态多面体体积与配位应变追踪**：
* 切换至 **Module 7**，载入轨迹后选择中心阳离子（如 `V`）与配体元素（如 `O`）以及配位截断半径。
* 点击 `⚡ Execute Polyhedral Tracking` 启动求解。
* 在右侧切换图表模式，查看 **`Distance vs Volume Scatter`** 散点图，并在右上角下拉框中在全系综或单原子位点间自由切换。