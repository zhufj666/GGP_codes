import os
import shutil
from setuptools import setup, Extension
from Cython.Build import cythonize

def find_py_files(directory, exclude_files):
    """找到指定目录下所有 .py 文件，并排除指定文件"""
    py_files = []
    for root, _, files in os.walk(directory):
        for file in files:
            if file.endswith(".py") and file not in exclude_files:
                py_files.append(os.path.join(root, file))
    return py_files

def compile_to_pyd(py_files):
    """将 .py 文件编译为 .pyd 文件"""
    for py_file in py_files:
        module_name = os.path.splitext(os.path.basename(py_file))[0]  # 模块名
        ext = Extension(module_name, [py_file])  # 构建 Cython 扩展
        setup(
            ext_modules=cythonize([ext], compiler_directives={'language_level': "3"}),
            script_args=["build_ext", "--inplace"],  # 构建在原地
        )
        print(f"Compiled: {py_file} -> {module_name}.pyd")

def delete_py_files(py_files):
    """删除 .py 文件"""
    for py_file in py_files:
        os.remove(py_file)
        print(f"Deleted: {py_file}")

# 项目路径（替换为你的项目路径）
project_directory = r"C:\Users\Administrator\Desktop\PW_v13"

# 要排除的文件列表
exclude_files = ["main.py", "setup.py"]

# 1. 找到所有需要编译的 .py 文件
py_files_to_compile = find_py_files(project_directory, exclude_files)

# 2. 编译 .py 文件为 .pyd 文件
compile_to_pyd(py_files_to_compile)

# 3. 删除原始 .py 文件
delete_py_files(py_files_to_compile)

print("Finished! All .py files (except excluded ones) have been compiled to .pyd and removed.")
