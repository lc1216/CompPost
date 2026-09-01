# CompPost Suite Pro (Comprehensive Edition)

专为计算材料学、凝聚态物理、固态电池电化学储能体系与固体电解质研发打造的高性能、模块化第一性原理结构处理与分子动力学（AIMD）/ 量子化学全流程后处理分析平台。

---

## 目录结构与模块架构

系统采用 PyQt6 顶层 Ribbon 架构与底层业务计算内核完全解耦设计，同级目录下仅保留唯一主入口 `CompPost_app.py`：

```text
CompPost/
│── CompPost_app.py                 # 【主程序入口】顶层胶囊导航栏与宽幅视窗调度
│── mod_core/                       # 【核心计算与底层 I/O】
│   ├── __init__.py
│   └── cv_utils.py                 # 大数据流式解析、ASE 通用读取器与 spglib 空间群引擎
│── mod_trajectory/                 # 【模块 1】CP2K ↔ POSCAR 轨迹与多维微观结构分析
│   ├── __init__.py
│   ├── tab_rdf.py                  # 高分辨单原子 / 元素对 RDF 与积分配位数 N(r)
│   ├── tab_coord.py                # 配位数、键长/键角双向截断与 ECoN/Baur/Robinson 畸变
│   ├── tab_strain.py               # 静态多面体凸包体积、表面积与球形度 (Sphericity)
│   ├── tab_voronoi.py              # 静态 Voronoi 拓扑指数 <n3,n4,n5,n6> 与共面/共边连通图
│   ├── tab_extract.py              # 多面体团簇物理切割、真空盒填充与坐标对齐
│   └── view_trajectory.py          # 模块主控制台
│── mod_freeze_defect/              # 【模块 2】超胞扩胞、空间固定与缺陷工程
│── mod_bvel/                       # 【模块 3】BVEL 软键价势能面计算前处理
│── mod_aimd/                       # 【模块 4】AIMD 输运动力学与热力学形貌分析 (MSD/VDOS/Haven/FEL)
│   ├── __init__.py
│   ├── dialogs.py                  # 报表导出与叠加态 CHGCAR/POSCAR 采样配置
│   ├── plots.py                    # 2D/3D FEL、VACF、VDOS 与 Haven 绘图引擎
│   ├── worker.py                   # 后台多线程张量与输运常数求解核心
│   └── view_aimd.py                # 动力学主交互面板
│── mod_pdos/                       # 【模块 5】SpinLab 自旋 PDOS 与费米/d-带中心分析
│── mod_hop_track/                  # 【模块 6】离子跃迁计数器、格位网络与动态 Voronoi 喉道追踪
│── mod_poly_strain/                # 【模块 7】动态多面体体积、配位应变与距离-体积映射
│   ├── __init__.py
│   ├── worker.py                   # 逐帧凸包与应变张量求解
│   ├── plots.py                    # 散点云、均值箱线带与呼吸 FFT 绘图
│   └── view_poly_strain.py         # 独立视窗主面板
└── mod_settings/                   # 【模块 8】全局视窗风格 (7 大主题) 与科研字体渲染

```

---

## 核心物理量、计算公式与谱线物理意义详解

### 1. 宏观输运动力学与微观协同机制 (AIMD Transport Dynamics)

#### 均方位移 (MSD, Mean Squared Displacement)

表征移动载流子（如 $\text{Li}^+, \text{Na}^+, \text{Mg}^{2+}, \text{F}^-$）随时间在三维实空间偏离初始格位的统计扩散范围。

* **总 MSD 算式**：



$$\text{MSD}(t) = \langle \Vert{}\mathbf{r}_i(t) - \mathbf{r}_i(0)\Vert{}^2 \rangle = \frac{1}{N} \sum_{i=1}^{N} \left[ (x_i(t) - x_i(0))^2 + (y_i(t) - y_i(0))^2 + (z_i(t) - z_i(0))^2 \right]$$


* **物理意义**：$\mathbf{r}_i(t)$ 为消除跨周期边界跳跃（Unwrap）并扣除宿主框架质心漂移（COM Drift Fix）后的绝对直角坐标。MSD 随时间增长的斜率直接正比于宏观离子电导率。


* **单位**：$\text{\AA}^2$。




* **各向异性晶轴投影分量 ($\text{MSD}_a, \text{MSD}_b, \text{MSD}_c$)**：



$$\text{MSD}_a(t) = \frac{1}{N} \sum_{i=1}^{N} \left\vert{} (\mathbf{r}_i(t) - \mathbf{r}_i(0)) \cdot \hat{\mathbf{u}}_a \right\vert{}^2, \quad \hat{\mathbf{u}}_a = \frac{\mathbf{a}}{\Vert{}\mathbf{a}\Vert{}}$$


* **物理意义**：将离子位移投影到晶格基矢方向，用于严格判定一维链状、二维层状或三维各向同性输运通道。





#### 自扩散系数 ($D_{\text{tracer}}$) 与运动指数 ($\alpha$)

* **爱因斯坦关系式 (Einstein Relation)**：



$$D = \frac{1}{6} \lim_{t \to \infty} \frac{\mathrm{d}}{\mathrm{d}t} \text{MSD}(t) \implies D \, (\text{cm}^2/\text{s}) = \frac{\text{Slope} \, (\text{\AA}^2/\text{ps})}{6} \times 10^{-4}$$



（单晶轴分量计算时分母为 2：$D_a = \frac{\text{Slope}_a}{2} \times 10^{-4}$）。


* **运动机制指数 (Motion Index, $\alpha$)**：



$$\text{MSD}(t) = B \cdot t^\alpha \implies \ln[\text{MSD}(t)] = \alpha \ln(t) + \ln(B)$$


* **$\alpha = 1.0$（标准自扩散 / 布朗运动）**：表明载流子已跨出局域势阱，进入长程连续随机行走区。


* **$\alpha < 1.0$（亚扩散 / Sub-diffusion）**：表明载流子被晶格骨架笼蔽束缚（Cage Trapping），大部分位移为势阱内的热振动。


* **$\alpha > 1.0$（超扩散 / Super-diffusion）**：表明存在弹道输运、协同推挤跃迁或相变诱导的定向集体流动。





#### 集体位移、集体扩散系数 ($D_\sigma$) 与哈文比率 (Haven Ratio, $H_R$)

* **集体电荷质心位移与 $D_\sigma$**：



$$\text{MSD}_{\text{col}}(t) = \frac{1}{N} \left\Vert{} \sum_{i=1}^{N} (\mathbf{r}_i(t) - \mathbf{r}_i(0)) \right\Vert{}^2, \quad D_\sigma = \frac{1}{6} \lim_{t \to \infty} \frac{\mathrm{d}}{\mathrm{d}t} \text{MSD}_{\text{col}}(t)$$


* **哈文比率 ($H_R$)**：



$$H_R = \frac{D_{\text{tracer}}}{D_\sigma}$$


* **$H_R \approx 1.0$（独立跃迁）**：单个离子在空位间独立跳跃，相互之间无电荷运动耦合。


* **$H_R < 0.85$（协同推挤 / Knock-on 机制）**：一个离子的跳跃诱发相邻离子向前协同推挤，产生集体电荷位移大于示踪位移，是快离子导体（超离子导体）的典型特征。


* **$H_R > 1.15$（反协同 / 关联碰撞）**：离子跳跃后极易由于局域排斥反弹回原格位，抑制宏观净电荷输运。





#### 斯托克斯-爱因斯坦剪切粘度 ($\eta$)

$$\eta = \frac{k_B T}{6 \pi r D} \implies \eta \, (\text{cP}) = \left( \frac{1.38 \times 10^{-23} \cdot T}{6\pi \cdot (1.0 \times 10^{-10}) \cdot (D \times 10^{-4})} \right) \times 10^3$$

* **物理意义**：估算液态电解质、熔盐或高温固态塑性相中载流子流动的微观内摩擦阻力。固态固体电解质中此值趋近于无穷大。



---

### 2. 振动光谱学与晶格声子动力学 (Vibrational Dynamics & VDOS)

#### 速度自相关函数 (VACF, Velocity Autocorrelation Function)

$$C_v(t) = \frac{\sum_{i=1}^N \langle \mathbf{v}_i(0) \cdot \mathbf{v}_i(t) \rangle}{\sum_{i=1}^N \langle \mathbf{v}_i(0) \cdot \mathbf{v}_i(0) \rangle}$$

* **谱线物理意义**：
* **$t=0$ 处 $C_v(0) = 1.0$**：初始速度记忆完全保留。


* **首次穿过零点并出现负极小值（Cage Effect 笼效应）**：表明移动离子在势阱内运动撞击到了周围阴离子骨架并发生速度反向弹回。


* **长时阻尼衰减至 0**：系统失去初始微观动力学记忆，进入统计平衡态。衰减越慢表明局域高频相干振动越持久。



#### 声子振动态密度谱 (VDOS / Phonon Spectrum)

$$\text{VDOS}(\nu) = \int_0^\infty C_v(t) \cdot w(t) \cos(2\pi \nu t) \, \mathrm{d}t, \quad \nu \, (\text{cm}^{-1}) = \nu \, (\text{THz}) \times 33.3564$$

* **谱线物理意义**：
* 对 VACF 施加 Hanning 窗函数后进行离散傅里叶变换，得到移动离子在不同振动频率上的功率谱。


* **$\nu \to 0$ 处强度 $\text{VDOS}(0) > 0$**：表明体系存在宏观平移扩散模式（非零扩散系数 $D \propto \text{VDOS}(0)$）。
* **中低频峰（$100 \sim 300\text{ cm}^{-1}$）**：对应移动阳离子的晶格呼吸骨架摇摆声子模（Attempt Frequency / 尝试跳跃频率）。
* **高频峰（$> 500\text{ cm}^{-1}$）**：对应过渡金属-氧/多阴离子团簇（如 $\text{P-O, S-O}$）的局域高频键伸缩振动。



---

### 3. 热力学自由能形貌与反应路径 (Free Energy Landscape)

#### 玻尔兹曼自由能分布 ($\Delta G$) 与一维势垒 (1D Profile)

* **二维自由能形貌 (2D FEL)**：



$$\Delta G(X, Y) \, (\text{eV}) = -8.617333 \times 10^{-5} \times T \times \ln \left[ \frac{P(X, Y)}{P_{\text{max}}} \right]$$


* **物理意义**：$X, Y$ 为宏观构型序参量（如 RMSD, 回转半径 $R_g$ 或主成分分量 PC1, PC2）。全局概率最大点定义为基态能级零点（$\Delta G = 0\text{ eV}$）。


* **能量漏斗与势阱（Basins）**：代表亚稳态晶体构型或格位局域捕获陷阱。
* **鞍点（Saddle Points）**：代表离子迁移过程中的物理过渡态。


* **一维迁移自由能势垒 (1D Migration Barrier)**：



$$\Delta G(X) \, (\text{eV}) = -8.617333 \times 10^{-5} \times T \times \ln \left[ \frac{P_{\text{KDE}}(X)}{P_{\text{max}}} \right]$$


* **物理意义**：沿单反应坐标提取的相对能量起伏，波谷与波峰之差即为离子长程输运的宏观自由能活化能垒（$\Delta G_{\text{act}}$）。



---

### 4. 晶体微观配位、键合与几何畸变 (Coordination & Structural Distortion)

#### 径向分布函数 ($g(r)$) 与积分配位数 ($N(r)$)

$$g(r) = \frac{1}{4\pi r^2 \rho_0 \Delta r} \frac{\langle N(r, r+\Delta r) \rangle}{N_{\text{center}}}, \quad N(r) = 4\pi \rho_0 \int_0^r {r'}^2 g(r') \, \mathrm{d}r'$$

* **谱线物理意义**：
* **第一尖锐峰位置 $r_{\text{peak}}$**：晶体或团簇中的平均平衡化学键长。
* **峰谷截断点（First Minimum）**：第一配位层与第二近邻配位层的物理边界半径 $R_{\text{cut}}$。
* **$N(r)$ 在第一峰谷处的平台高度**：直接给出第一配位壳层的平均几何配位数（如八面体配位对应 $N=6$，四面体对应 $N=4$）。



#### 晶体学畸变指数 (Baur Distortion $D$, Robinson $\sigma^2$, Quadratic Elongation $\lambda$)

* **Baur 键长畸变指数 ($D$)**：



$$D = \frac{1}{N_{\text{bond}}} \sum_{i=1}^{N_{\text{bond}}} \frac{\vert{}d_i - \bar{d}\vert{}}{\bar{d}}$$


* **物理意义**：衡量多面体中化学键长的离散不对称度。理想多面体 $D = 0$；Jahn-Teller 效应诱导的四方拉长八面体（如 $\text{Mn}^{3+}, \text{V}^{3+}$）会导致 $D$ 显著升高。




* **Robinson 键角方差 ($\sigma^2$)**：



$$\sigma^2 = \frac{1}{N_{\text{angle}} - 1} \sum_{j=1}^{N_{\text{angle}}} (\theta_j - \theta_{\text{ideal}})^2$$


* **物理意义**：量化配位夹角偏离标准对称角（八面体 $90.0^\circ$，四面体 $109.47^\circ$）的刚性变形程度。




* **二次伸长率 (Quadratic Elongation, $\lambda$)**：

$$\lambda = \frac{1}{N_{\text{bond}}} \sum_{i=1}^{N_{\text{bond}}} \left( \frac{d_i}{d_0} \right)^2$$


* **物理意义**：无量纲畸变度，直接反映多面体偏离正多面体的剪切膨胀程度。



#### Hoppe 有效配位数 (ECoN, Effective Coordination Number)

$$\text{ECoN} = \sum_{i=1}^{N} w_i, \quad w_i = \exp\left[ 1.0 - \left( \frac{d_i}{d_{\text{av}}} \right)^6 \right], \quad d_{\text{av}} = \frac{\sum d_i \cdot \exp[1.0 - (d_i/d_{\text{min}})^6]}{\sum \exp[1.0 - (d_i/d_{\text{min}})^6]}$$

* **物理意义**：克服硬球截断半径突变带来的误差，为远距离弱键合配体赋予基于距离衰减的高斯连续平滑权重 $w_i$，精确给出非标准配位多面体的连续有效配位数值。

---

### 5. Voronoi 空间剖分、拓扑指数与骨架连通性 (Voronoi Topology & Networks)

#### Voronoi 拓扑指数 ($\langle n_3, n_4, n_5, n_6 \rangle$)

* **定义**：通过三维 Wigner-Seitz 原胞算法构建每个原子的第一布里渊实空间配位胞。$n_i$ 代表该 Voronoi 多面体中由 $i$ 条边构成的多边形面的数量。
* **特征拓扑指纹**：
* $\langle 0, 0, 12, 0 \rangle$：理想正二十面体（Icosahedron，非晶/液相高密短程有序标志）。
* $\langle 0, 6, 0, 8 \rangle$：截角八面体（Truncated Octahedron，BCC 晶格标志）。
* $\langle 0, 4, 8, 0 \rangle$：标准 FCC / HCP 密堆积配位特征。
* $\langle 0, 6, 0, 0 \rangle$：理想六配位八面体。



#### 动态骨架喉道瓶颈半径 ($R_{\text{bottle}}(t)$)

$$R_{\text{bottle}}(t) = \sqrt{\frac{A_{\text{facet}}(t)}{\pi}}$$

* **谱线物理意义**：
* 移动离子在相邻配位笼之间迁移时，必须穿过共享的 Voronoi 多边形截面（Facet）。


* **$R_{\text{bottle}}(t)$ 时序演化曲线**：直接反映晶格热振动呼吸作用对离子扩散瓶颈通道的瞬时开闭效应。
* **与跳跃事件叠加**：可清晰观察到离子跳跃发生的瞬间，伴随着 $R_{\text{bottle}}$ 出现瞬时极大值（瓶颈喉道被热涨落打开）。



---

### 6. 动态多面体体积、配位应变与距离映射 (Dynamic Polyhedral Strain)

#### 瞬时凸包体积 ($V(t)$) 与球形度 ($\Psi(t)$)

$$\Psi(t) = \frac{\pi^{1/3} (6 V(t))^{2/3}}{A(t)}$$

* **物理意义**：$V(t)$ 为配位多面体凸包瞬时体积，$\Psi = 1.0$ 对应理想球体，$\Psi \approx 0.846$ 对应正八面体，$\Psi \approx 0.753$ 对应正四面体。量化热涨落下多面体形状的动态偏离。

#### 局域体积应变 ($\varepsilon_{\text{vol}}$) 与剪切应变 ($\eta_{\text{shear}}$)

$$\varepsilon_{\text{vol}}(t) = \frac{\bar{V}(t) - V_0}{V_0} \times 100\%, \quad \eta_{\text{shear}}(t) = \frac{\vert{}\bar{V}(t) - V_0\vert{}}{2 V_0} \times 100\%$$

* **物理意义**：表征由阳离子价态波动、极化子跳跃或机械应力诱发的晶格微区膨胀/收缩应变。

#### 距离-体积映射曲线与散点谱 ($d \sim V$)

* **横坐标 $d(t)$**：各原子相对于 $t=0$ 初始位置的长程绝对位移距离 $d_i(t) = \Vert{}\mathbf{r}_i(t) - \mathbf{r}_i(0)\Vert{}$。
* **纵坐标 $V(t)$**：该中心原子瞬时的配位多面体体积。
* **拟合斜率 $\mathrm{d}V/\mathrm{d}d$ 与相关系数 $R(d, V)$**：
* **负斜率（$\mathrm{d}V/\mathrm{d}d < 0$）**：离子向外迁移脱出原本格位时，受到通道挤压，配位多面体发生收缩变形。
* **离散点云**：按单原子位点（$\text{Na}\#1, \text{Na}\#2$）着色，快速筛选出产生反常大位移与严重晶格畸变的特征活性位点。



#### 晶格呼吸振动模式 (Breathing Mode Phonon FFT)

$$I(\nu) = \left\vert{} \mathcal{F} \left\{ (\bar{V}(t) - \langle V \rangle) \cdot w(t) \right\} \right\vert{}$$

* **谱线物理意义**：将多面体平均体积的时域波动进行傅里叶变换，识别多阴离子骨架（如 $\text{PO}_4^{3-}, \text{SiO}_4^{4-}$）的主导呼吸振动频率峰（通常位于 $200 \sim 600\text{ cm}^{-1}$）。

---

### 7. 离子跳跃动力学与格位网络统计 (Ion Hopping Kinetics)

#### 驻留时间概率分布 ($P(\tau)$) 与尝试频率 ($\Gamma$)

* **驻留时间 ($\tau$)**：离子在一个稳态平衡势阱内持续停留的时间跨度。
* **跳跃尝试频率 ($\Gamma$)**：

$$\Gamma = \frac{1}{\langle \tau \rangle} \, (\text{ps}^{-1} \text{ 或 } \text{THz})$$


* **谱线物理意义**：
* **$P(\tau)$ 指数衰减（$P(\tau) \propto e^{-\tau/\tau_0}$）**：表明符合标准的马尔可夫泊松跳跃过程。
* **累计跳跃阶梯图 (Cumulative Hop Timeline)**：阶梯平台代表静止等待，跳折台阶代表跳跃事件。曲线整体斜率直接反映宏观迁移速率常数。



---

### 8. 自旋量子电子结构分析 (Quantum SpinLab & PDOS)

#### 费米能级对齐与自旋密度算式

* **费米能级标定**：$E - E_F = 0.0\text{ eV}$，价带顶/导带底边界基准线。
* **自旋密度差分谱 ($\Delta D(E)$)**：

$$\Delta D(E) = D_\uparrow(E) - D_\downarrow(E)$$


* **谱线物理意义**：正值代表自旋向上电子占优，负值代表自旋向下占优。峰位与峰面积直接反映局域原子未配对电子自旋磁矩分布。


* **自旋极化率 ($P(E)$)**：

$$P(E) = \frac{D_\uparrow(E) - D_\downarrow(E)}{D_\uparrow(E) + D_\downarrow(E)}$$


* **物理意义**：表征材料在费米能级附近的自旋极化程度（$P(E_F) = \pm 1.0$ 对应理想半金属 Half-metal）。


* **累积净自旋电子数 ($\Delta N(E)$)**：

$$\Delta N(E) = \int_{-\infty}^{E} (D_\uparrow(E') - D_\downarrow(E')) \, \mathrm{d}E'$$


* **物理意义**：随能量积分给出的净自旋电子积累量，在 $E=E_F$ 处的值即为体系的总自旋磁矩（Bohr magneton $\mu_B$）。



#### $d$-带中心积分能级 ($\varepsilon_d$)

$$\varepsilon_d = \frac{\int_{E_{\min}}^{E_{\max}} E \cdot \rho_d(E) \, \mathrm{d}E}{\int_{E_{\min}}^{E_{\max}} \rho_d(E) \, \mathrm{d}E}$$

* **物理意义**：根据 Hammer-Nørskov 的 $d$-带中心理论，过渡金属催化剂与电极表面活性位点的 $\varepsilon_d$ 越靠近费米能级（越偏向正值），其前线反键轨道填充越少，对反应物分子或界面离子的成键吸附越强。

---

### 9. 软键价势能面 (BVEL Energy Landscape)

$$\text{BVEL}(\mathbf{r}) = \sum_{i} E_{i}(\mathbf{r}) = \sum_{i} \left[ D_0 \cdot \left( \exp\left[ 2\alpha (R_0 - r_i) \right] - 2\exp\left[ \alpha (R_0 - r_i) \right] \right) + \frac{q_{\text{ion}} q_i}{r_i} \text{erfc}\left(\frac{r_i}{C}\right) \right]$$

* **物理意义**：基于经典 Pauling 键价理论（Bond Valence Sum）与 Morse 势能，直接在三维空间网格上扫描移动阳离子的静电与化学斥力势阱，预测最低阻力的三维渗透网络（Percolation Pathways）。

---

## 快速运行与依赖安装

```bash
# 1. 推荐使用 Anaconda 构建纯净 Python 3.10 环境
conda create -n comppost python=3.10 -y
conda activate comppost

# 2. 安装核心图形与科学计算库
pip install PyQt6 numpy scipy matplotlib

# 3. 安装晶体结构解析与晶体学支持库 (强烈推荐)
pip install ase pymatgen MDAnalysis spglib

```

### 启动平台

在项目根目录下直接执行唯一主程序：

```bash
python CompPost_app.py

```