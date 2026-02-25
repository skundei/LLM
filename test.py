import os
from pathlib import Path
cur_dir=os.path.dirname(os.path.abspath(__file__)) # 获取脚本的绝对路径后得到脚本的目录
cur_dir=Path(cur_dir)
print(cur_dir)
print(type(cur_dir))