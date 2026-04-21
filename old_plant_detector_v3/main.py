import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import threading
import os
import warnings
import geopandas as gpd
from shapely.errors import ShapelyDeprecationWarning

# 导入自定义模块
from generate_small_plot import generate_small_plot_main
from extract_cultivate import process_enhanced_plant_region

# 忽略警告
warnings.filterwarnings("ignore", category=ShapelyDeprecationWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

class ProcessingApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Pineapple Plot Processing")
        self.geometry("750x800")

        # 创建滚动条框架
        self.canvas = tk.Canvas(self)
        self.scrollbar = tk.Scrollbar(self, orient="vertical", command=self.canvas.yview)
        self.scrollable_frame = tk.Frame(self.canvas)

        self.scrollable_frame.bind(
            "<Configure>",
            lambda e: self.canvas.configure(scrollregion=self.canvas.bbox("all"))
        )
        self.canvas.create_window((0, 0), window=self.scrollable_frame, anchor="nw")
        self.canvas.configure(yscrollcommand=self.scrollbar.set)

        self.canvas.pack(side="left", fill="both", expand=True)
        self.scrollbar.pack(side="right", fill="y")

        self.create_widgets()

    def create_widgets(self):
        # 标题
        title = tk.Label(self.scrollable_frame, text="Pineapple Plot Processing System",
                         font=("Arial", 16, "bold"))
        title.pack(pady=10)

        # 输入TIF文件
        tk.Label(self.scrollable_frame, text="Input TIF File:").pack(pady=5)
        tif_frame = tk.Frame(self.scrollable_frame)
        tif_frame.pack(pady=5)
        self.tif_entry = tk.Entry(tif_frame, width=60)
        self.tif_entry.pack(side=tk.LEFT, padx=5)
        tk.Button(tif_frame, text="Browse", command=self.select_tif_file).pack(side=tk.LEFT)

        # 输入地块SHP文件
        tk.Label(self.scrollable_frame, text="Plot Shapefile:").pack(pady=5)
        plot_frame = tk.Frame(self.scrollable_frame)
        plot_frame.pack(pady=5)
        self.plot_entry = tk.Entry(plot_frame, width=60)
        self.plot_entry.pack(side=tk.LEFT, padx=5)
        tk.Button(plot_frame, text="Browse", command=self.select_plot_file).pack(side=tk.LEFT)

        # 输入点SHP文件
        tk.Label(self.scrollable_frame, text="Points Shapefile:").pack(pady=5)
        points_frame = tk.Frame(self.scrollable_frame)
        points_frame.pack(pady=5)
        self.points_entry = tk.Entry(points_frame, width=60)
        self.points_entry.pack(side=tk.LEFT, padx=5)
        tk.Button(points_frame, text="Browse", command=self.select_points_file).pack(side=tk.LEFT)

        # 输出目录
        tk.Label(self.scrollable_frame, text="Output Folder:").pack(pady=5)
        out_frame = tk.Frame(self.scrollable_frame)
        out_frame.pack(pady=5)
        self.out_entry = tk.Entry(out_frame, width=60)
        self.out_entry.pack(side=tk.LEFT, padx=5)
        tk.Button(out_frame, text="Browse", command=self.select_output_dir).pack(side=tk.LEFT)

        # 参数设置框架
        params_frame = tk.LabelFrame(self.scrollable_frame, text="Processing Parameters", padx=10, pady=10)
        params_frame.pack(pady=15, padx=20, fill=tk.X)

        # scale 参数
        tk.Label(params_frame, text="Small Plot Scale (default 0.1):").grid(row=0, column=0, sticky=tk.W, pady=5)
        self.scale_entry = tk.Entry(params_frame, width=15)
        self.scale_entry.insert(0, "0.1")
        self.scale_entry.grid(row=0, column=1, sticky=tk.W, pady=5)

        # buffer_dist 参数
        tk.Label(params_frame, text="Buffer Distance (m, default 0.3):").grid(row=1, column=0, sticky=tk.W, pady=5)
        self.buffer_entry = tk.Entry(params_frame, width=15)
        self.buffer_entry.insert(0, "0.3")
        self.buffer_entry.grid(row=1, column=1, sticky=tk.W, pady=5)

        # area_threshold 参数
        tk.Label(params_frame, text="Area Threshold (sq m, default 2.0):").grid(row=2, column=0, sticky=tk.W, pady=5)
        self.area_entry = tk.Entry(params_frame, width=15)
        self.area_entry.insert(0, "2.0")
        self.area_entry.grid(row=2, column=1, sticky=tk.W, pady=5)

        # 进度条
        tk.Label(self.scrollable_frame, text="Progress:").pack(pady=5)
        self.progress_var = tk.IntVar()
        self.progress_bar = ttk.Progressbar(self.scrollable_frame, orient="horizontal",
                                             length=400, mode="indeterminate", variable=self.progress_var)
        self.progress_bar.pack(pady=5)

        # 状态标签
        self.status_label = tk.Label(self.scrollable_frame, text="Ready", fg="blue")
        self.status_label.pack(pady=5)

        # 开始按钮
        self.start_btn = tk.Button(self.scrollable_frame, text="Start Processing",
                                    command=self.start_processing, bg="green", fg="white",
                                    font=("Arial", 12), height=2, width=20)
        self.start_btn.pack(pady=20)

        # 日志文本框
        tk.Label(self.scrollable_frame, text="Processing Log:", font=("Arial", 10, "bold")).pack(pady=5)
        self.log_text = tk.Text(self.scrollable_frame, height=12, width=80)
        self.log_text.pack(pady=5)

        log_scroll = tk.Scrollbar(self.log_text)
        log_scroll.pack(side=tk.RIGHT, fill=tk.Y)
        self.log_text.config(yscrollcommand=log_scroll.set)
        log_scroll.config(command=self.log_text.yview)

    # 文件选择函数
    def select_tif_file(self):
        path = filedialog.askopenfilename(title="Select TIF File",
                                           filetypes=[("TIFF files", "*.tif *.tiff"), ("All files", "*.*")])
        if path:
            self.tif_entry.delete(0, tk.END)
            self.tif_entry.insert(0, path)

    def select_plot_file(self):
        path = filedialog.askopenfilename(title="Select Plot Shapefile",
                                           filetypes=[("Shapefile", "*.shp"), ("All files", "*.*")])
        if path:
            self.plot_entry.delete(0, tk.END)
            self.plot_entry.insert(0, path)

    def select_points_file(self):
        path = filedialog.askopenfilename(title="Select Points Shapefile",
                                           filetypes=[("Shapefile", "*.shp"), ("All files", "*.*")])
        if path:
            self.points_entry.delete(0, tk.END)
            self.points_entry.insert(0, path)

    def select_output_dir(self):
        path = filedialog.askdirectory(title="Select Output Folder")
        if path:
            self.out_entry.delete(0, tk.END)
            self.out_entry.insert(0, path)

    def log_message(self, msg):
        self.log_text.insert(tk.END, msg + "\n")
        self.log_text.see(tk.END)
        self.update_idletasks()

    def start_processing(self):
        # 获取输入路径
        tif_path = self.tif_entry.get().strip()
        plot_path = self.plot_entry.get().strip()
        points_path = self.points_entry.get().strip()
        out_dir = self.out_entry.get().strip()

        if not all([tif_path, plot_path, points_path, out_dir]):
            messagebox.showerror("Error", "All input fields are required!")
            return

        for p in [tif_path, plot_path, points_path]:
            if not os.path.exists(p):
                messagebox.showerror("Error", f"File not found: {p}")
                return

        if not os.path.exists(out_dir):
            os.makedirs(out_dir, exist_ok=True)

        # 读取参数
        try:
            scale = float(self.scale_entry.get())
            buffer_dist = float(self.buffer_entry.get())
            area_threshold = float(self.area_entry.get())
        except ValueError:
            messagebox.showerror("Error", "Parameters must be valid numbers.")
            return

        # 禁用按钮，启动进度条
        self.start_btn.config(state=tk.DISABLED)
        self.status_label.config(text="Processing...", fg="orange")
        self.progress_bar.start(10)
        self.log_text.delete(1.0, tk.END)

        # 启动处理线程
        thread = threading.Thread(target=self.run_processing,
                                   args=(tif_path, plot_path, points_path, out_dir,
                                         scale, buffer_dist, area_threshold))
        thread.daemon = True
        thread.start()

    def run_processing(self, tif_path, plot_path, points_path, out_dir,
                       scale, buffer_dist, area_threshold):
        try:
            self.log_message("="*50)
            self.log_message("Processing started")
            self.log_message(f"TIF: {tif_path}")
            self.log_message(f"Plot: {plot_path}")
            self.log_message(f"Points: {points_path}")
            self.log_message(f"Output: {out_dir}")
            self.log_message(f"Parameters: scale={scale}, buffer={buffer_dist}, area_thresh={area_threshold}")
            self.log_message("="*50)

            # 1. 读取并转换坐标系
            self.log_message("Reading shapefiles...")
            big_plot_gdf = gpd.read_file(plot_path).to_crs("EPSG:3857")
            points_gdf = gpd.read_file(points_path).to_crs("EPSG:3857")

            # 2. 生成小图斑和线
            self.log_message("Generating small plots and lines...")
            small_plot, lines_gdf = generate_small_plot_main(tif_path, big_plot_gdf, scale=scale)

            # 保存中间结果
            small_plot_path = os.path.join(out_dir, 'small_plot2.shp')
            lines_path = os.path.join(out_dir, 'lines.shp')
            small_plot.to_file(small_plot_path, encoding='utf-8')
            lines_gdf.to_file(lines_path, encoding='utf-8')
            self.log_message(f"Saved: {small_plot_path}")
            self.log_message(f"Saved: {lines_path}")

            # 3. 提取种植区
            self.log_message("Extracting cultivate region...")
            cultivate_region = process_enhanced_plant_region(tif_path, points_gdf, big_plot_gdf,
                                                              buffer_dist=buffer_dist)
            cultivate_path = os.path.join(out_dir, 'cultivate_region.shp')
            cultivate_region.to_file(cultivate_path, encoding='utf-8')
            self.log_message(f"Saved: {cultivate_path}")

            # 4. 减法处理
            self.log_message("Subtracting features from big plot...")
            results = self.subtract_features_from_bigplot(small_plot, cultivate_region,
                                                           area_threshold=area_threshold)
            results_path = os.path.join(out_dir, 'results.shp')
            results.to_file(results_path, encoding='utf-8')
            self.log_message(f"Saved: {results_path}")

            self.log_message("Processing completed successfully!")
            self.after(0, self.processing_done, True, "All files processed.")

        except Exception as e:
            import traceback
            traceback.print_exc()
            self.log_message(f"ERROR: {str(e)}")
            self.after(0, self.processing_done, False, str(e))

    def subtract_features_from_bigplot(self, small_plot_gdf, plant_region_gdf, area_threshold=2.0):
        """从大图框中减去种植区，分离碎块并删除小面积部分。"""
        target_crs = "EPSG:3857"

        small_plot_gdf_geom = small_plot_gdf.geometry.make_valid().unary_union
        plant_region_gdf_geom = plant_region_gdf.geometry.make_valid().unary_union

        final_geom = small_plot_gdf_geom.difference(plant_region_gdf_geom)

        result_gdf = gpd.GeoDataFrame(geometry=[final_geom], crs=target_crs)
        result_gdf = result_gdf.explode(index_parts=False).reset_index(drop=True)

        if not result_gdf.empty:
            result_gdf = result_gdf[result_gdf.geometry.area >= area_threshold].copy()

        result_gdf = result_gdf[
            (result_gdf.geometry.notnull()) &
            (~result_gdf.geometry.is_empty) &
            (result_gdf.geometry.type.isin(['Polygon', 'MultiPolygon']))
        ]

        self.log_message(f"Subtraction complete. Remaining features: {len(result_gdf)}")
        return result_gdf

    def processing_done(self, success, message):
        self.progress_bar.stop()
        self.start_btn.config(state=tk.NORMAL)
        if success:
            self.status_label.config(text="Completed", fg="green")
            messagebox.showinfo("Success", message)
        else:
            self.status_label.config(text="Error", fg="red")
            messagebox.showerror("Error", f"Processing failed: {message}")

if __name__ == "__main__":
    app = ProcessingApp()
    app.mainloop()