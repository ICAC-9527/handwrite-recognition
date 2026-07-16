import cv2
import numpy as np
import os
import sqlite3
import pickle
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import Dense, Flatten, Conv2D, MaxPooling2D, Dropout
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.datasets import mnist
from tensorflow.keras.utils import to_categorical

# ========== 配置路径 ==========
DB_PATH = 'mnist_corrections.db'
MODEL_PATH = '/home/kali/Desktop/demo.ai_work/mnist_high_accuracy_model.h5'
IMG_FOLDER = '/home/kali/Desktop/num_recognize'

os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
os.makedirs(IMG_FOLDER, exist_ok=True)

# ========== 1. 数据库 ==========
def init_db():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute('''CREATE TABLE IF NOT EXISTS corrections
                 (id INTEGER PRIMARY KEY AUTOINCREMENT,
                  image_blob BLOB NOT NULL,
                  label INTEGER NOT NULL)''')
    conn.commit()
    conn.close()

def save_correction(image_tensor, label):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    blob = pickle.dumps(image_tensor)
    c.execute("INSERT INTO corrections (image_blob, label) VALUES (?, ?)", (blob, label))
    conn.commit()
    conn.close()
    print(f"✅ 纠正样本已保存：数字 {label}")

def load_corrections():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("SELECT image_blob, label FROM corrections")
    rows = c.fetchall()
    conn.close()
    if not rows:
        return np.array([]), np.array([])
    images = []
    labels = []
    for blob, label in rows:
        img = pickle.loads(blob)
        images.append(img[0])
        labels.append(label)
    return np.array(images), np.array(labels)

# ========== 2. 轻量高精度模型 ==========
def build_fast_accurate_model():
    model = Sequential([
        Conv2D(32, (3, 3), activation='relu', input_shape=(28, 28, 1)),
        MaxPooling2D((2, 2)),
        Conv2D(64, (3, 3), activation='relu'),
        MaxPooling2D((2, 2)),
        Flatten(),
        Dense(128, activation='relu'),
        Dropout(0.5),
        Dense(10, activation='softmax')
    ])
    model.compile(
        optimizer=Adam(learning_rate=1e-3),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    return model

# ========== 3. 快速训练 ==========
def train_fast_model():
    print("\n⚡ 开始训练轻量高精度模型（预计几分钟内完成）...")
    
    (x_train, y_train), (x_test, y_test) = mnist.load_data()
    x_train = x_train.reshape(-1, 28, 28, 1).astype('float32') / 255.0
    x_test = x_test.reshape(-1, 28, 28, 1).astype('float32') / 255.0
    y_train = to_categorical(y_train, 10)
    y_test = to_categorical(y_test, 10)

    datagen = ImageDataGenerator(
        rotation_range=10,
        width_shift_range=0.1,
        height_shift_range=0.1,
        zoom_range=0.1,
        shear_range=0.1,
        fill_mode='constant',
        cval=0
    )
    datagen.fit(x_train)

    model = build_fast_accurate_model()
    
    callbacks = [
        EarlyStopping(monitor='val_loss', patience=5, restore_best_weights=True, verbose=1),
        ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3, min_lr=1e-6, verbose=1),
        ModelCheckpoint(MODEL_PATH, monitor='val_accuracy', save_best_only=True, verbose=1)
    ]

    history = model.fit(
        datagen.flow(x_train, y_train, batch_size=64),
        epochs=20,
        validation_data=(x_test, y_test),
        callbacks=callbacks,
        verbose=1
    )

    test_loss, test_acc = model.evaluate(x_test, y_test, verbose=0)
    print(f"\n✅ 模型训练完成！测试集准确率: {test_acc:.4f}")
    print(f"✅ 模型已保存至: {MODEL_PATH}")
    return model

# ========== 4. 【优化版】预处理：增加横线去除，其他不动 ==========
def preprocess_image_smart(img_source, is_from_canvas=False):
    """
    统一输出：黑底白字，28x28，值归一化到[0,1]
    图片模式增加横线去除，画布模式保持不变
    """
    if not is_from_canvas:
        img = cv2.imread(img_source)
        if img is None:
            raise ValueError("无法读取图片")
    else:
        img = img_source

    if len(img.shape) == 3:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    else:
        gray = img

    # 简单去噪
    denoised = cv2.GaussianBlur(gray, (3, 3), 0)

    # OTSU 自动二值化
    _, thresh = cv2.threshold(denoised, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # 智能背景判断：如果图像边缘（四角）平均像素值 > 127，说明是白底，需反转
    h, w = thresh.shape
    corners = [thresh[0,0], thresh[0,w-1], thresh[h-1,0], thresh[h-1,w-1]]
    if np.mean(corners) > 127:
        thresh = 255 - thresh   # 翻转成黑底白字

    if not is_from_canvas:
        # ★ 新增：去除水平长线条（如作业本横线）
        # 使用形态学“开运算”先腐蚀再膨胀，细的水平线会被去除，数字主干保留
        horizontal_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 1))  # 宽15高1，专门匹配横线
        thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, horizontal_kernel)
        # 再做一个轻微的闭运算连接数字内部可能被误伤的微小断裂
        close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, close_kernel)

    # 找数字轮廓
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    if contours:
        valid_contours = [c for c in contours if cv2.contourArea(c) > 50]
        if valid_contours:
            c = max(valid_contours, key=cv2.contourArea)
            x, y, w_box, h_box = cv2.boundingRect(c)
            digit_roi = thresh[y:y+h_box, x:x+w_box]
        else:
            digit_roi = thresh
    else:
        digit_roi = thresh

    # 保持比例缩放到 20x20 左右，并居中于 28x28
    h_roi, w_roi = digit_roi.shape
    max_dim = max(w_roi, h_roi)
    if max_dim == 0:
        final = np.zeros((28, 28), dtype=np.float32)
    else:
        scale = 20.0 / max_dim
        new_w = int(w_roi * scale)
        new_h = int(h_roi * scale)
        resized = cv2.resize(digit_roi, (new_w, new_h), interpolation=cv2.INTER_AREA)
        
        pad_w = (28 - new_w) // 2
        pad_h = (28 - new_h) // 2
        
        final = cv2.copyMakeBorder(
            resized, 
            pad_h, 28 - new_h - pad_h, 
            pad_w, 28 - new_w - pad_w, 
            cv2.BORDER_CONSTANT, 
            value=0
        )

    final = final.astype(np.float32) / 255.0
    final = np.expand_dims(final, axis=(0, -1))
    return final

# ========== 5. 批量识别（未改动） ==========
def batch_recognize(model):
    if not os.path.exists(IMG_FOLDER):
        print(f"❌ 图片文件夹不存在: {IMG_FOLDER}")
        return
    img_list = [os.path.join(IMG_FOLDER, f) for f in os.listdir(IMG_FOLDER)
                if f.lower().endswith(('.jpg', '.png', '.jpeg', '.bmp'))]
    if not img_list:
        print(f"❌ 请放入图片到: {IMG_FOLDER}")
        return
    
    print("\n" + "="*60)
    print(f"📸 批量识别开始 (自适应黑白背景+去横线)")
    print("="*60)
    
    for img_path in sorted(img_list):
        try:
            digit_tensor = preprocess_image_smart(img_path, is_from_canvas=False)
            pred = model.predict(digit_tensor, verbose=0)
            num = np.argmax(pred)
            conf = np.max(pred) * 100
            print(f"{os.path.basename(img_path):<25} → 数字: {num}  置信度: {conf:.2f}%")
        except Exception as e:
            print(f"{os.path.basename(img_path):<25} → 处理出错: {str(e)}")

# ========== 6. 手写画布识别（完全未改动） ==========
def handwrite_recognize(model):
    canvas_size = 600
    window_name = "Handwrite Recognition"

    canvas = np.zeros((canvas_size, canvas_size), dtype=np.uint8)
    brush_size = 18
    last_point = None

    status_text = "Ready | R:Recog C:Clear S:Save Q:Quit"
    status_color = (200, 200, 200)

    def draw_status(img):
        cv2.rectangle(img, (0, canvas_size-30), (canvas_size, canvas_size), (30, 30, 30), -1)
        cv2.putText(img, status_text, (10, canvas_size-10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, status_color, 1)

    def on_mouse(event, x, y, flags, param):
        nonlocal last_point
        if event == cv2.EVENT_LBUTTONDOWN:
            last_point = (x, y)
            cv2.circle(canvas, (x, y), brush_size, 255, -1)
        elif event == cv2.EVENT_MOUSEMOVE and flags == cv2.EVENT_FLAG_LBUTTON:
            if last_point:
                cv2.line(canvas, last_point, (x, y), 255, brush_size)
                last_point = (x, y)
        elif event == cv2.EVENT_LBUTTONUP:
            last_point = None

    try:
        cv2.namedWindow(window_name)
        temp_black = np.zeros((canvas_size, canvas_size, 3), dtype=np.uint8)
        cv2.imshow(window_name, temp_black)
        cv2.waitKey(100)
        cv2.setMouseCallback(window_name, on_mouse)
    except Exception as e:
        print(f"窗口初始化失败: {e}")
        return

    print("\n🎨 手写识别模式已启动（画笔是白色，背景黑色）")
    print("键盘：R-识别 C-清除 S-纠错保存 Q-退出\n")

    while True:
        display = cv2.cvtColor(canvas, cv2.COLOR_GRAY2BGR)
        draw_status(display)
        
        try:
            cv2.imshow(window_name, display)
        except:
            break
            
        key = cv2.waitKey(30) & 0xFF
        
        if key == ord('r') or key == ord('R'):
            if np.count_nonzero(canvas) == 0:
                status_text = "Canvas is empty"
                status_color = (0, 0, 255)
                continue
            
            try:
                digit_tensor = preprocess_image_smart(canvas, is_from_canvas=True)
                pred = model.predict(digit_tensor, verbose=0)
                num = np.argmax(pred)
                conf = np.max(pred) * 100
                
                status_text = f"Result: {num} | Conf: {conf:.1f}%"
                status_color = (0, 255, 0)
                
                temp = display.copy()
                cv2.putText(temp, status_text, (20, 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)
                cv2.imshow(window_name, temp)
                cv2.waitKey(2000)
                
            except Exception as e:
                status_text = f"Error"
                status_color = (0, 0, 255)
        
        elif key == ord('c') or key == ord('C'):
            canvas.fill(0)
            last_point = None
            status_text = "Cleared | R:Recog C:Clear S:Save Q:Quit"
            status_color = (200, 200, 200)
        
        elif key == ord('s') or key == ord('S'):
            if np.count_nonzero(canvas) == 0:
                status_text = "Canvas is empty"
                status_color = (0, 0, 255)
                continue
            
            digit_tensor = preprocess_image_smart(canvas, is_from_canvas=True)
            predicted_num = np.argmax(model.predict(digit_tensor, verbose=0))
            
            try:
                correct_label = int(input(f"\n当前识别为: {predicted_num}\n请输入正确数字(0-9): ").strip())
                if 0 <= correct_label <= 9:
                    save_correction(digit_tensor, correct_label)
                    status_text = f"Saved: {correct_label}"
                    status_color = (0, 255, 0)
            except:
                status_text = "Invalid Input"
                status_color = (0, 0, 255)
        
        elif key == ord('q') or key == ord('Q') or key == 27:
            break

    try:
        cv2.destroyAllWindows()
    except:
        pass
    print("已退出手写识别模式")

# ========== 主程序 ==========
if __name__ == "__main__":
    init_db()

    print("\n" + "="*60)
    print("🔧 智能手写数字识别系统（稳定版）")
    print("="*60)
    print("  1 - 批量识别图片（支持白底/黑底自动适应+去横线）")
    print("  2 - 手写数字识别（黑背景，白笔画）")
    print("  3 - 重新训练模型（几分钟完成）")
    print("="*60)
    
    choice = input("请输入数字 (1, 2 或 3): ").strip()

    if choice == '3':
        if os.path.exists(MODEL_PATH):
            os.remove(MODEL_PATH)
            print("已删除旧模型，开始训练...")
        model = train_fast_model()
        print("\n训练完成！现在可以选1或2直接使用了。")
    
    elif choice in ('1', '2'):
        if not os.path.exists(MODEL_PATH):
            print("❌ 没有模型！请先选 3 训练模型。")
        else:
            model = load_model(MODEL_PATH)
            print("✅ 模型加载成功")
            if choice == '1':
                batch_recognize(model)
            else:
                handwrite_recognize(model)
    else:
        print("❌ 无效输入，再见。")
