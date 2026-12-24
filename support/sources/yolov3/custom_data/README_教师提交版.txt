教师提交版不携带完整 CVAT 图片和 XML 标注。运行课程辅助脚本时，请自行准备 CVAT 导出的图片目录和 XML 文件。

推理：python .\course_support\run_inference.py --image <图片路径>
一批训练：python .\course_support\run_dataset_train_one_batch.py --images-dir <图片目录> --annotation <XML路径>
