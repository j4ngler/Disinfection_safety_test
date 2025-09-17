from icrawler.builtin import GoogleImageCrawler
import os, time

BASE_DIR = r'D:/Intern/PPE/slippers_person_dataset'
# số ảnh tối đa tải cho mỗi từ khóa (có thể tăng nếu muốn)
PER_KEYWORD = 200

KEYWORDS = [
    'person wearing slippers',
    'people wearing slippers',
    'man wearing slippers',
    'woman wearing slippers',
    'person wearing crocs',
    'people wearing crocs',
    'người đi dép tổ ong',
    'người đi dép',
    'nhân viên đi dép tổ ong',
]

def count_images(path: str) -> int:
    exts = ('.jpg', '.jpeg', '.png', '.webp')
    return sum(1 for f in os.listdir(path) if f.lower().endswith(exts))

def main():
    os.makedirs(BASE_DIR, exist_ok=True)
    total_before = count_images(BASE_DIR)
    print(f"📁 Lưu vào: {BASE_DIR} | Đang có: {total_before} ảnh")

    for kw in KEYWORDS:
        try:
            crawler = GoogleImageCrawler(storage={'root_dir': BASE_DIR})
            # dùng 'medium' để tăng số lượng kết quả; có thể đổi 'large' nếu ưu tiên chất lượng
            crawler.crawl(keyword=kw, max_num=PER_KEYWORD, filters={'size': 'medium'})
        except Exception as e:
            print(f"⚠️ Lỗi khi tải '{kw}': {e}")
        time.sleep(2)
        print(f"✅ '{kw}' → tổng hiện có: {count_images(BASE_DIR)} ảnh")

    total_after = count_images(BASE_DIR)
    print(f"🎉 Hoàn tất: thêm {total_after - total_before} ảnh, tổng: {total_after}")

if __name__ == '__main__':
    main()
