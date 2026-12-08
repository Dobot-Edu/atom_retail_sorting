"""抓取坐标配置与离线计算；不创建相机、通信或运动接口。"""
import json
import math
from pathlib import Path

CONFIG_PATH = Path(__file__).resolve().parents[1] / 'config' / 'sorting_grasp_config.json'


def load_grasp_config(path=CONFIG_PATH):
    config = json.loads(Path(path).read_text(encoding='utf-8'))
    if config.get('units') != 'mm' or config.get('frame') != 'torso_link':
        raise ValueError('抓取配置必须使用torso_link坐标系、毫米单位')
    for side in ('left', 'right'):
        entry = config[side]
        for key in ('vision_offset_mm', 'grasp_correction_mm'):
            values = entry[key]
            if not isinstance(values, list) or len(values) != 2 or not all(
                    isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in values):
                raise ValueError(f'{side}.{key}必须是两个有限数值')
        height = entry['grasp_height_mm']
        if isinstance(height, bool) or not isinstance(height, (int,float)) or not math.isfinite(height):
            raise ValueError(f'{side}.grasp_height_mm必须为有限毫米数值')
    return config


def pixel_to_robot_xy(matrix, pixel, side, config):
    if side not in ('left','right'):
        raise ValueError('抓取侧必须为left或right')
    u,v = map(float,pixel)
    raw = [sum(float(row[i])*value for i,value in enumerate((u,v,1.0))) for row in matrix]
    if len(raw) != 2 or not all(math.isfinite(value) for value in raw):
        raise ValueError('仿射输出必须是两个有限坐标')
    entry = config[side]
    corrected = [raw[i]+entry['vision_offset_mm'][i]+entry['grasp_correction_mm'][i] for i in range(2)]
    return raw, corrected
