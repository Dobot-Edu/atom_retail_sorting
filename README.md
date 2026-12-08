# ATOM 商超分拣演示系统

本工程用于 DOBOT ATOM-W 饮料分拣：识别货架上的**饮料**，左右手各取一瓶，导航至放料台放置，再返回待机点。包含视觉、机器人接口、导航通信、语音和点动工具。

随附标定及补偿用于已验证现场，更换货架、停靠位置或相机姿态后需重新核对。

## 目录

1. [环境与启动准备](#environment)
2. [地图与现场配置](#configuration)
3. [检查与运行](#operation)
4. [抓取、放置与速度调整](#tuning)
5. [点动与重新标定](#calibration)
6. [常见问题](#troubleshooting)

<a id="environment"></a>
## 1. 环境与启动准备

### 1.1 准备条件

| 项目 | 要求 |
|---|---|
| 设备 | ATOM-W、RealSense 相机、稳定货架与放料台 |
| 软件 | 兼容 Linux、已配置的 Conda `Atom` 环境、DobotEX、Walle |
| 机器人 | 本体服务已启动，无报警；对应使能及 **DobotEX 灵巧手开关已开启** |
| 现场 | 双手为空，运动范围和导航通道空旷，首次验证有人看护急停 |
| 饮料 | 模型支持、尺寸及握持条件已经验证的瓶型，直立摆放 |

### 1.2 机器人设备连接与模式切换

- ·安卓手机安装 Dobot EX app。手机接入机器人本体WiFi网络，Wi-Fi名称一般为**ATOMW-xxxx-xxxx** ，密码为**12345678**。

- 在 Dobot EX 中连接机器人，账号：**admin**、密码：**a**。

- 首次连接机器人会显示有报警信息，点击清除报警，然后逐一点击上使能、阻尼模式、调试模式。
  ![DobotEX002](./docs/images/DobotEX002.jpg)

  ![DobotEX003](./docs/images/DobotEX003.jpg)

  ![DobotEX004](./docs/images/DobotEX004.jpg)

  ![DobotEX001](./docs/images/DobotEX001.jpg)

- 在 Dobot EX中，设备—>灵巧手及配件—>灵巧手设置—>傲意灵巧手，保持**开关开启**。

  ![DobotEX005](./docs/images/DobotEX005.jpg)

  ![DobotEX006](./docs/images/DobotEX006.jpg)

  ![DobotEX007](./docs/images/DobotEX007.jpg)

### 1.3 登录机器人 PC2

打开远程桌面，登录Atom PC2，输入192.168.8.13:3390，用户名：dobotpc2，密码：123456。

![001](./docs/images/001.png)

![002](./docs/images/002.png)

### 1.4 激活运行环境

每个新终端都执行：

```bash
cd /home/dobotpc2/实际路径/atom_retail_sorting
source ./activate.sh
python -c "import sys; print(sys.executable)"
```

解释器应指向 `Atom` 环境，例如 `/home/dobotpc2/miniforge3/envs/Atom/bin/python`。

### 1.5 新机器安装环境与依赖（已有可用 `Atom` 环境时不必重复安装）

以下供新电脑复建，参考本机 Linux x86_64 / Python 3.8.20 的实际依赖版本；其他架构需另做适配。主要依赖与用途如下，Python 直接依赖清单见 [requirements-runtime.txt](requirements-runtime.txt)，间接依赖由安装工具解析：

| 用途 | 安装包与参考版本 |
|---|---|
| Python 与图形界面 | Python 3.8.20、Conda `tk`（提供 `tkinter` 点动窗口） |
| 数值计算 | `numpy==1.23.0`、`scipy==1.10.1` |
| 机器人运动学、求解 | Conda `pinocchio=3.1.0`、`casadi=3.6.5`；`ruckig==0.6.5`、`spatialmath-python==1.1.14` |
| 模型与绘图 | `meshcat==0.3.2`、`matplotlib==3.7.5`、`colorama==0.4.6` |
| 检测推理 | `torch==2.3.0`、`torchvision==0.18.0` |
| 相机与图像 | `pyrealsense2==2.55.1.6486`、`opencv-python==5.0.0.93`、`Pillow==10.4.0` |
| 机器人 DDS 通信 | `cyclonedds==0.10.5` |
| 推理配套依赖 | `PyYAML`、`requests`、`tqdm`、`pandas`、`seaborn`、`psutil`、`ultralytics-thop`，版本已写入清单 |

`vendor/` 已包含机器人 SDK、DDS 消息及配套 Ultralytics 源码，**不需要再安装 PyPI 的 `atom`、`pinocchio` 或 `ultralytics` 同名包**。

**步骤 1：准备 Conda 并创建环境。** 安装适合目标机器的 Miniforge/Conda 后，在新终端执行；若根目录不同，替换第一行路径。以下 `create` 只用于尚无 `Atom` 环境的新机器pc。

```bash
source "$HOME/miniforge3/etc/profile.d/conda.sh"
conda create -n Atom -c conda-forge python=3.8.20 pip \
    numpy=1.23.0 scipy=1.10.1 pinocchio=3.1.0 casadi=3.6.5 tk
conda activate Atom
cd /实际路径/atom_retail_sorting
```

Pinocchio 使用 [官方 Conda 安装渠道](https://github.com/stack-of-tasks/pinocchio#conda)，其碰撞检测、Eigen 等原生库由 Conda 解析安装；不要用 `pip install pinocchio` 代替。

**步骤 2：安装匹配的 PyTorch。** CPU 与 CUDA 两种命令只选一种。无可用 NVIDIA GPU 时选 CPU；有 GPU 时先确认驱动支持 CUDA 12.1。版本组合及索引见 [PyTorch 官方历史版本说明](https://pytorch.org/get-started/previous-versions/#v230)。

```bash
# CPU 版
python -m pip install torch==2.3.0 torchvision==0.18.0 \
    --index-url https://download.pytorch.org/whl/cpu

# 或 CUDA 12.1 版
python -m pip install torch==2.3.0 torchvision==0.18.0 \
    --index-url https://download.pytorch.org/whl/cu121
```

**步骤 3：安装其余 Python 依赖并检查。** 

```bash
python -m pip install -r requirements-runtime.txt
python -m pip check
python -c "import tkinter, cv2, pinocchio, cyclonedds, pyrealsense2, torch; print('基础依赖导入通过'); print('CUDA可用:', torch.cuda.is_available())"
python run_sorting.py --check
python run_teach.py --check
python list_cameras.py
```

### 1.6 安装 CycloneDDS（已安装时忽略此步骤）

CycloneDDS 用于机器人 DDS 通信，包含原生库和 Python 绑定。**当前环境已可用，无需重装。** 新机器pc先激活 `Atom`，按以下方式安装，版本统一为 **0.10.5**。

**解压构建和安装。** 

请将以下命令中的路径替换为当前项目目录下实际存在的 CycloneDDS 目录。

```bash
#1.解压
unzip cyclonedds.zip
cd cyclonedds

#2.创建构建目录
rm -rf build
mkdir build
cd build

#2.配置 CMake
cmake .. -DCMAKE_INSTALL_PREFIX=$CONDA_PREFIX

#3.编译
make -j$(nproc)

#4.安装
sudo make install

#5.设置环境变量
export CYCLONEDDS_HOME=$CONDA_PREFIX
export CMAKE_PREFIX_PATH=$CONDA_PREFIX:$CMAKE_PREFIX_PATH

#6. 安装 Python 绑定
pip install --no-cache-dir cyclonedds==0.10.5
```

**配置运行环境变量** 

```bash
export CYCLONEDDS_URI="/home/dobotpc2/实际路径/atom_retail_sorting/config/cyclonedds.xml"
```

### 1.7 工程文件速查

```text
atom_retail_sorting/
├── run_sorting.py          # 分拣主控
├── run_vision.py           # 相机与饮料识别
├── run_teach.py            # 点动界面
├── list_cameras.py         # 查询相机名称、序列号
├── activate.sh             # 环境激活
├── requirements-runtime.txt # 分拣运行依赖，配合第1.3节安装
├── retail_sorting/         # 任务流程、视觉、通信、语音
├── config/                 # 现场配置与标定点
├── assets/                 # 检测权重、机器人模型、语音
├── vendor/                 # 配套机器人SDK及推理代码
├── docs/images/            # 本文配图
├── software/               # DobotEX及瓦力建图软件安装包 
├── logs/                   # 运行时生成的日志
```

<a id="configuration"></a>
## 2. 地图与现场配置

### 3.1 Walle 建图与点位

**底盘上位机：** <u>**[睿易+V2.1.2.exe]**</u>

1、电脑连接机器本体的Wi-Fi，打开建图软件上位机，主页面选择 **配置工具**

![003](./docs/images/003.png)

2、点击添加按钮，添加设备，**IP：192.168.8.4、账号：admin、密码：admin123456**

![004](./docs/images/004.png)

3、双击添加的设备，会自动连接上机器，可在设备状态查看底盘的状态。

![005](./docs/images/005.png)

4、回到主页，点击地图实验室，点击右上角连接AMR，连接机器。

![006](./docs/images/006.png)

5、点击新建地图：

![009](./docs/images/009.png)

6、点击2D在线初始，开始扫图

注意：通过键盘按键控制底盘行走，若无反应则需要按一下底盘上的确认按钮，控制底盘行走完成扫图；扫图完成后，点击右上角完成扫图并保存。

![010](./docs/images/010.png)

![011](./docs/images/011.png)

![keyboard](./docs/images/keyboard.png)

7、在地图中添加点位。注意：没有添加点位，地图是无法下发到底盘的；

![012](./docs/images/012.png)

8、点击选择，选中相应点位，点击点位属性，可对点位编号和点位名称进行修改；

注意：**工程默认设置3个点位及编号**（待机点1004、取料点1001、放料点1003），如需修改需要根据实际情况更新配置文件，点位编号是SDK下发控制用到的编号

在 [config/demo.json](config/demo.json) 中填写现场新建的点位编号及朝向：

| 用途             | 点位字段 / 当前值     | 朝向字段 / 当前值         |
| ---------------- | --------------------- | ------------------------- |
| 初始化到待机点   | `home_station`：1004  | `startup_heading_deg`：0° |
| 取料             | `pick_station`：1001  | `pick_heading_deg`：90°   |
| 放料             | `place_station`：1003 | `place_heading_deg`：0°   |
| 完成后返回待机点 | 同一个 `home_station` | `return_heading_deg`：0°  |

朝向按现场地图与底盘接口定义确认

![013](./docs/images/013.png)

![014](./docs/images/014.png)

9、点击新建路径，将点位连接起来

![015](./docs/images/015.png)

10、 同样，选中路径，可编辑路径属性，建议将速度设低一点（0.5m/s）

![016](./docs/images/016.png)

11、地图编辑完成后，先点击保存，再点击发送至AMR，将地图发送到AMR，否则修改的点位信息无法同步更新。

![017](./docs/images/017.png)

12、点击AMR，AMR控制，确认下载地图，将地图从AMR上下载下来，然后检查地图与所发送的地图是否一致，避免地图发送失败

![018](./docs/images/018.png)

![019](./docs/images/019.png)

13、若AMR位置不准确或观察与实际图中位置不符，可以点击重定位，重新定位；

点击导航到点，选择目标点位并观察底盘是否到达；

**注意：AMR要在点位上或者路径上，才可以导航，如果下发点位导航机器人没有移动，需要手动按机器人底盘位置的 “复位” 键，然后调整机器人位置在点位上或者路径上**

![020](./docs/images/020.png)

14、至此底盘的操作基本完成，如果底盘报警，可以在配置页面查看报警，通过按底盘上的维护和确认按钮清除报警。

### 2.2 相机与识别

查询相机序列号，不开启视频流或机器人控制：

```bash
python list_cameras.py
```

将对应序列号写入 `config/demo.json` 的 `camera_serial`。

<a id="operation"></a>

## 3. 检查与运行

### 3.1 离线检查

```bash
python run_sorting.py --check
python run_teach.py --check
```

检查配置、标定文件、模型、权重及依赖，不连接机器人或开启相机。通过后仍需验证现场导航、实际抓取和放置。

### 3.2 终端 A：启动视觉并确认摆瓶范围

```bash
cd /home/dobotpc2/实际路径/atom_retail_sorting
source ./activate.sh
python run_vision.py
```

看到相机窗口及 `饮料视觉监听 ('127.0.0.1', 65432)` 后，检查：

- 当前 640×480 图像中，**框中心 X≤300 分给左手，X>300 分给右手**；灰色中线在 300，不是 320。
- `config/detection_zones.json` 的 `drink_zone` 当前为 `[170,60,420,230]`，表示 `[x1,y1,x2,y2]`；筛选的是**框中心**。
- 按 `l` 拖动选取货架 ROI 并保存；按 `r` 恢复本次启动时加载的 ROI；按 `q` 退出视觉。
- 绿色 `ACCEPT` 框表示通过当前筛选；橙色等其他框需查看原因：`CONF` 置信度、`CLASS` 类别、`ROI` 区域、`SIDE_DONE` 请求侧、`NOT_UPRIGHT` 宽高比。

瓶子须在对应侧、ROI 和**实物验证过的可达区域**内。检测框通过不等于可以在整个视野任意摆瓶抓取。正式取料时头部为 `[0°,30°]`，视觉启动本身不会调整头部；现场核对及标定均应使用正式拍照姿态。

### 3.3 终端 B：运行一轮

确认地图和配置正确、双手空着、灵巧手已开启、放料台高度合适，并退出点动或其他控制程序：

```bash
cd /home/dobotpc2/实际路径/atom_retail_sorting
source ./activate.sh
python run_sorting.py
```

| 阶段 | 动作 |
|---|---|
| 初始化 | 腰部到 0°，导航待机点，调整头部及升降，双臂归位 |
| 预备与取料 | 双手张开、双臂抬起，到取料点后拍照；两侧依次伸取、握合、抬升、回撤 |
| 放置 | 到放料点，接近、竖直下放、停稳、松手，先抬高再收臂 |
| 返回 | 返回待机点，双臂垂下，播报完成并退出主控 |

每轮两侧各取一瓶，先后顺序由视觉候选决定。默认只运行一轮；视觉进程不会随主控结束自动退出。

无有效目标时会因找目标或通信超时终止，不会无限等补料。两侧任一失败都会停止本轮，可能留下另一手已持瓶的状态。**程序提示动作完成并不代表检测到持瓶成功，需观察两侧拿稳、无滑落以及放后不倒。**

### 3.4 停止与重启

主控终端按 `Ctrl+C`；视觉窗口按 `q`。`Ctrl+C` 不等于硬件急停，也不会自动松手或安全归位；存在碰撞风险时使用官方急停流程。

中断后先确认持瓶、手臂位置及报警。主控重启会重新初始化并张手，**不要在持瓶悬空时直接重启**。

<a id="tuning"></a>
## 4. 抓取、放置与速度调整

以下为当前配置快照，实际以 JSON 为准。每次只做小量、单项调整。

### 4.1 抓取 XY 补偿与高度

编辑 [config/sorting_grasp_config.json](config/sorting_grasp_config.json)：

```text
检测框中心(u,v) → 对应侧二维映射 → 工具XY
最终XY = 工具XY + vision_offset_mm + grasp_correction_mm
```

坐标参考系为 `torso_link`，单位毫米：**X 正向为机器人前方，Y 正向为机器人自身左侧**，不是操作者面对机器人时的左右。小量残余误差优先改 `grasp_correction_mm`，保留基准 `vision_offset_mm`。

| 侧别 | `vision_offset_mm` | `grasp_correction_mm` | `grasp_height_mm` |
|---|---|---|---:|
| 左手 | `[30,5]` | `[-80,-40]` | 110 |
| 右手 | `[40,-60]` | `[-10,-20]` | 120 |

| 希望移动的方向 | 在现有值上调整 |
|---|---|
| 向前 / 向后 1cm | 补偿 X 加 / 减 10 |
| 向机器人左 / 右 1cm | 补偿 Y 加 / 减 10 |
| 抓握点升高 / 降低 1cm | 该侧 `grasp_height_mm` 加 / 减 10 |

例如右手再向右 1cm，将 `grasp_correction_mm` 从 `[-10,-20]` 改为 `[-10,-30]`。抓取高度相对躯干，**不是货架离地高度**；抓起后的抬升另由 `retail_sorting/grasp.py` 控制，当前为 50mm。

XY 随目标像素位置变化，伸手长度不是固定值；Z、抓取朝向与接近策略为预设。左右工具定义不同，不要直接互相复制 RPY 或删除右手工具偏移。不同位置误差不一致、拇指推瓶或只用指尖夹瓶时，应检查停靠、工具与路径，不能只增加补偿。

### 4.2 放料高度、下降及抬手

编辑 [config/motion.json](config/motion.json)：

| 参数 | 当前值 | 作用 |
|---|---:|---|
| `PLACE_HEIGHT_OFFSET_M` | 0.11 | 相对基准姿态的高度增量，**改变最终松手点** |
| `PLACE_APPROACH_HEIGHT_M` | 0.03 | 从最终点上方 3cm 竖直下放，**不改变最终松手点** |
| `PLACE_SETTLE_SECONDS` | 0.5 | 最终到位后、松手前等待，单位秒 |
| `PLACE_RETREAT_HEIGHT_M` | 0.05 | 松手后先抬高 5cm，再收臂 |

高度单位为米。例如，**松手点降低 2cm：将当前 `0.11` 改为 `0.09`**；升高 2cm 则改为 `0.13`。这个数是相对代码基准的增量，不是瓶底距台面的距离，且同时影响左右手。

- 瓶底先顶台、松手后倒：检查是否过低，必要时升高最终点。
- 悬空松手、落下后倒：检查是否过高，必要时降低最终点。
- 单侧倾倒：先确认是否抓起时已歪斜，再检查该侧放料姿态与支撑，不能只改双侧共用高度。

台面变化较大或需单侧调整时，需要核对 `retail_sorting/workflow.py` 中 `SortingDemo.place()` 的左右基准姿态。到站后的总等待还包含关节过渡、下放和顺序开手，不能全部靠 `PLACE_SETTLE_SECONDS` 缩短。

### 4.3 速度、头部与升降

| 配置位置 | 参数 | 说明 |
|---|---|---|
| `config/motion.json` | `GRASP_SPEED_SCALE=0.1` | 抓取伸取/回撤、放料最后下放及松手后抬升 |
| 同上 | `PLACE_SPEED_SCALE=1.0` | 放料关节过渡及放完后的关节收臂 |
| 同上 | `tcp_vel/tcp_acc`、`joint_vel/joint_acc` | 基础规划参数；与比例共同生效，由FAE统一调整 |
| 同上 | `lift_ready_rad=[-0.54,1.36,-0.9]` | 初始化升降目标，三个机构关节角，单位弧度 |
| `retail_sorting/workflow.py` | `SortingDemo.pick()` 的 `head_control` | 正式取料拍照角度 `[0°,30°]` |
| `vendor/atom/atom_api.py` | `hand_control()` | 手指插补默认 0.5 秒，不是握力参数 |

减速验证可先将 `GRASP_SPEED_SCALE` 从 `0.1` 改为 `0.05`，但其他动作不会全部减半。不要通过修改 `CYCLE` 控制周期来提速。

升降的三个角度不能直接换算成“升高几厘米”。应先通过已验证操作调整并读取关节值，再更新配置。升降或头部变化后需重新检查 ROI、标定和抓放间隙。

<a id="calibration"></a>
## 5. 点动与重新标定

**日常运行不需要重新标定。** 更换取料停靠位置、货架层、相机姿态、升降或工具定义后，先核对原标定是否仍有效。首次重新采点由 FAE 操作。

### 5.1 点动入口

停止分拣主控，确认空手、无报警及路径空旷后运行：

```bash
python run_teach.py --check  # 离线检查
python run_teach.py          # 普通左右臂点动
python run_teach.py --manual # 完整手动模式，仅供调试
```

普通模式不会自动抬臂、张手或归位。手臂选择 `0=左臂，1=右臂`；TCP 按钮单击平移 2mm、旋转 0.5°，关节按钮单击 2°。每步停稳再操作，不连续点击积累目标。使用“停止点动”停止后续指令。

“标定打印”输出当前工具 XYZ（毫米）和 RPY（度）；界面实时 XYZ 为米，注意单位。工具变换来自 `motion.json`，不要误改 TOOL。保存的 `teach_points.json` 仅记录示教点，不会自动替换主控抓放姿态；完整手动模式允许更多实际运动操作。

### 5.2 标定文件与采点流程

当前使用**像素中心 `(u,v)` 到工具平面 `(X,Y)` 的二维仿射映射**，不是完整三维手眼标定；Z 仍由 `grasp_height_mm` 固定。

| 侧别 | 像素点文件 | 对应工具XY文件 |
|---|---|---|
| 左手 | `config/calibration/camPosLeft.txt` | `config/calibration/robPosLeft.txt` |
| 右手 | `config/calibration/camPosRigth.txt` | `config/calibration/robPosRight.txt` |

`Rigth` 为保留拼写，不要更名；不需要原工程的 `camPosT_1.txt`。每行两个数，同一行对应同一个摆瓶位置；相机文件是像素 `u v`，机器人文件是 `torso_link` 下工具 `X Y`，单位毫米。

1. 备份 `config/`，固定正式取料停靠、头部 `[0°,30°]`、升降、货架层、分辨率、抓握高度和工具姿态。
2. 每侧选择至少 3 个非共线位置，建议 6 个以上分散点，并保留未参与拟合的位置作独立验证。
3. 手未遮挡瓶子时，从该侧视觉请求日志读取稳定的框中心 `center=(u,v)`；此后瓶子不动。单纯预览框不能代替核对正式请求的采样值。
4. 用点动将空手对准正确握持位置，保持同侧高度及姿态一致；停稳后点“标定打印”，记录工具 XY，并另记 Z、RPY 核对一致性。
5. 撤手后再换瓶位，按行写入对应的两个文件，行数必须一致，不能左右混用或分别排序。
6. 新采样若已记录正确握持点，先将该侧两级 XY 补偿均归零，避免旧补偿重复叠加；保留固定 Z 配置。运行 `python run_sorting.py --check`，再用独立位置及单轮实物验证，最后补必要的小量残余修正。

本版本没有一键立瓶采点向导；正式视觉坐标请求使用 `retail_sorting.protocol.VisionClient`，请求为 `resultOK:left` / `resultOK:right`，测试与主控不能同时占用视觉连接。采点后程序启动时自动计算映射矩阵，不需另存矩阵文件。

<a id="troubleshooting"></a>
## 6. 常见问题

日志位于 `logs/`：主控 `control-*.log`、视觉 `vision-*.log`、普通点动 `calibration-teach-*.log`。排查时保留**启动命令、完整异常、当前持瓶/手臂状态及最近修改的配置**。

| 现象 | 优先检查 |
|---|---|
| 包已安装却提示 `ModuleNotFoundError` | 新终端重新激活，检查 `sys.executable`；用当前解释器的 `python -m pip show 包名` 核对 |
| 相机打不开或窗口报错 | 序列号、USB、设备占用；视觉窗口需图形桌面/远程桌面，纯 SSH 不一定可显示 |
| TCP 连接拒绝 | 先启动视觉并等待“监听”，检查地址、端口及旧客户端占用 |
| 有框但不抓 | 检查类别、置信度、框中心 ROI、X=300 分侧；查看拒绝原因及 `RESULT:NONE` |
| 到站失败或一直等底盘 | Walle 地图、定位、点号、朝向，再检查 DDS 网卡和网络；不要用旧 SDK 覆盖现有底盘适配 |
| 抓取位置偏差明显 | 停靠距离/朝向、头部、升降、货架层、标定及工具；最后才做小量补偿 |
| 手指不握合 | DobotEX 灵巧手开关、命令及底层服务；上电初始化正常不代表握合已启用 |
| 日志完成但未拿稳 | 观察是否拇指推瓶、仅指尖接触或滑落；命令缓存/动作完成日志不等于实际持物确认 |
| 逆解、限位、报警或失能 | 停止动作，由 FAE/官方工具核查目标与报警；不要关闭检查或反复重启强行执行 |
| 参数修改未生效 | 确认修改的是本工程配置，保存后退出旧进程并重启 |

不要直接运行 `vendor/atom/robot_upper_control.py` 等 SDK 的历史测试入口来恢复姿态，其中预设动作不属于本现场流程。

<a id="delivery"></a>
