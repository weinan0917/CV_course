"""Bundled examples selected from the course inputs or project evaluation sets."""


def example(label, path, second=None, *, when=None, source=None, second_source=None, reference=False, expected=None):
    item = {"label": label, "path": path}
    for key, value in (("path2", second), ("when", when), ("source", source),
                       ("source2", second_source), ("reference", reference), ("expected", expected)):
        if value:
            item[key] = value
    return item


def photos(folder, entries, **kwargs):
    return [example(label, f"{folder}/{path}", **kwargs) for label, path in entries]


def only(field, *values):
    return {field: list(values)}


def face_pairs(operation):
    context = only("operation", operation)
    return [
        example("同人 · 两张原图", "faces/Anthony_Hopkins_0001.jpg",
                "faces/Anthony_Hopkins_0002.jpg", when=context),
        example("异人 · 两张原图", "faces/Anthony_Hopkins_0001.jpg",
                "faces/course-other-face.jpg", when=context),
    ]


BASIC_IMAGES = [("人像", "lena.png"), ("米粒", "rice.png")]
FACE_GROUP = "faces/2008_002506.jpg"
FACE_REF = "faces/Anthony_Hopkins_0001.jpg"
VEHICLE_IMAGES = [(f"道路测试图 {i}", f"test{i}.jpg") for i in range(1, 7)]
MASK_PRIMARY = ("2383514521_1fc8d7b0de_z.jpg", "12283150_12d37e6389_z.jpg", "3862500489_6fd195d183_z.jpg")
FASTER_PRIMARY = ("000000397354.jpg", "000000575970.jpg", "000000040471.jpg",
                  "000000074209.jpg", "000000480122.jpg", "000000530836.jpg", "000456.jpg",
                  "000542.jpg", "001150.jpg", "001763.jpg", "004545.jpg")
BOVW_CLASSES = (("城市", "city"), ("人像", "face"), ("绿地", "green"),
                ("建筑外观", "house_building"), ("室内", "house_indoor"),
                ("办公室", "office"), ("海景", "sea"))
CIFAR_LABELS = ("mountain", "forest", "seal", "mushroom", "sea", "tulip", "camel",
                "butterfly", "cloud", "apple", "sea", "skunk", "streetcar", "rocket",
                "lamp", "lion", "tulip", "wolf", "rose", "orange")
CIFAR_NAMES = ("山", "森林", "海豹", "蘑菇", "海洋", "郁金香", "骆驼", "蝴蝶", "云",
               "苹果", "海洋", "臭鼬", "有轨电车", "火箭", "灯", "狮子", "郁金香", "狼", "玫瑰", "橙子")



def bev_pair(name, label):
    folder = "sources/sift_bev/sample" + ("" if name == "turn" else f"/{name}")
    return example(label, f"extension/bev/{name}-a.png", f"extension/bev/{name}-b.png",
                   source=f"{folder}/a.pcd", second_source=f"{folder}/b.pcd")


SAMPLE_SETS = {
    "pixels": photos("basic", BASIC_IMAGES + [("课程图片", "2.png")]),
    "transforms": [
        example("课程融合图 A / B", "basic/fusion1.png", "basic/fusion2.png", when=only("operation", "融合")),
        *photos("basic", BASIC_IMAGES + [("低对比度图", "pout.png")],
                when=only("operation", "灰度", "对数", "伽马", "仿射")),
    ],
    "filters": [*photos("basic", [("课程米粒", "rice.png"), ("课程人像", "lena.png")]),
                example("带噪图", "sift/noise.png")],
    "deconv": photos("basic", BASIC_IMAGES, when=only("source", "图像")),
    "sift": [
        *photos("sift", [("课程纹理盒", "box.png"), ("盒子所在场景", "box_in_scene.png"),
                         ("课程人像", "lena.png")], when=only("operation", "特征提取")),
        example("埃菲尔铁塔 · 两个视角", "sift/Eiffel_2.jpg", "sift/Eiffel_1.jpg",
                when=only("operation", "特征点匹配")),
        example("纹理盒 · 模板与场景", "sift/box.png", "sift/box_in_scene.png",
                when=only("operation", "特征点匹配")),
        example("课程拼接 · 挂饰左右视图", "sift/in1.png", "sift/in2.png",
                when=only("operation", "匹配与拼接")),
    ],
    "bovw": [example(f"{label} · 测试图 {i}", f"bovw/{key}-{i}.jpg", expected=key)
             for i in (2, 1) for label, key in BOVW_CLASSES],
    "lenet": [example(str(i), f"digits/mnist-{i}.png", expected=str(i))
              for i in (7, 0, 1, 2, 3, 4, 5, 6, 8, 9)],
    "cifar100": [example(f"{CIFAR_NAMES[i]} · 测试图 {i+1:02}", f"cifar-{i}.png", expected=CIFAR_LABELS[i])
                 for i in (4, *range(4), *range(5, len(CIFAR_LABELS)))],
    "cluster3d": [example("课程 Lenna · 图像分割", "course4/Lenna.png"),
                  example("米粒图 · 图像分割", "basic/rice.png")],
    "slic": [example("课程 Lenna", "course4/Lenna.png"), example("米粒图", "basic/rice.png")],
    "canny": photos("course4", [("课程圆形测试图", "circle.jpg"), ("课程几何图形", "shapessm.jpg"),
                               ("课程实景", "mecca06.jpg")]),
    "fcn": [example("课程语义分割 · 骑行者", "fcn/rider.jpg")],
    "fasterrcnn": photos("fasterrcnn", [(f"课程检测图 {i+1}", name) for i,name in enumerate(FASTER_PRIMARY)]),
    "maskrcnn": photos("detection", [(f"课程实例分割图 {i+1}", name) for i,name in enumerate(MASK_PRIMARY)]),
    "yolov3": [
        *photos("yolov3", [("课程示例 · 狗、自行车与车辆", "dog-cycle-car.png"), ("鹰", "eagle.jpg"),
                           ("杯子", "cup1.jpg")], when=only("model", "COCO 预训练")),
        example("课程几何图形", "shapes/0320.png", when=only("model", "几何图形自训练")),
    ],
    "yolov1": [example("课程几何图形 · 责任网格", "shapes/0320.png")],
    "vehicle": [
        *photos("vehicles", VEHICLE_IMAGES, when=only("method", "HOG + SVM")),
        *[example(f"道路图 {i} · 车辆模板搭配", f"vehicles/test{i}.jpg",
                  f"vehicles/test{i}-template.png", when=only("method", "模板匹配")) for i in (1, 6)],
    ],
    "viola": [example("课程多人合照", "faces/solvay-conference.jpg"), example("三人合照", FACE_GROUP)],
    "facenet": [*face_pairs("单人比对"), example("课程三人合照", FACE_GROUP, when=only("operation", "多人检测"))],
    "retinaface": [example("课程 RetinaFace 测试图", "faces/retinaface-test.jpg"),
                   example("课程三人合照", FACE_GROUP), example("单人关键点", FACE_REF)],
    "arcface": [
        *face_pairs("两图验证"),
        example("三人合照 · 演示参考图库", FACE_GROUP, FACE_REF, when=only("operation", "识别"), reference=True),
        example("单人查询 · 演示参考图库", "faces/Anthony_Hopkins_0002.jpg", FACE_REF,
                when=only("operation", "识别"), reference=True),
        example("课程参考照片 · 登记", FACE_REF, when=only("operation", "登记")),
        example("另一张单人照片 · 登记", "faces/Anthony_Hopkins_0002.jpg", when=only("operation", "登记")),
    ],
    "bev-registration": [bev_pair("turn","转弯"), bev_pair("crossing","路口"),
                         bev_pair("junction","交叉口复核"), bev_pair("bend","弯道路段复核")],
    "yolo11": [example("VisDrone · 改进版卡车案例", "extension/yolo11.jpg"),
               example("VisDrone · 道路场景", "extension/visdrone/0000001_02999_d_0000005.jpg")],
    "fall-detection": [example("跌倒片段", "extension/fall.mp4"),
                       example("日常活动片段", "extension/normal.mp4")],
    "alphapose": photos("motion", [("姿态图 A", "01-person-1.jpg"), ("姿态图 B", "02-person-2.jpg"),
                                  ("姿态视频", "06-pose.mp4")]),
    "openpose": photos("motion", [("姿态图 B", "02-person-2.jpg"), ("姿态图 A", "01-person-1.jpg"),
                                 ("姿态视频", "06-pose.mp4")]),
    "i3d": photos("motion", [("射箭", "03-archery.mp4"), ("篮球", "03-basketball.mp4"),
                            ("短动作片段", "03-short_action.mp4")]),
    "optical-flow": [example("课程道路视频", "motion/04-vtest.mp4")],
    "joint-kalman": [example("课程姿态视频与配套关键点", "motion/06-pose.mp4")],
    "deep-sort": [example("课程道路视频", "motion/07-vtest.mp4")],
}


def matching_examples(spec, params):
    return [item for item in spec.get("examples", ())
            if all(params.get(key) in values for key, values in item.get("when", {}).items())]
