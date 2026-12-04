"""Danh mục dữ liệu giả lập cho hoá đơn tổng hợp.

Tên cửa hàng đều là tên tự đặt (không dùng thương hiệu có thật).
Giá tính theo nghìn đồng (k); khoảng giá tham khảo mặt bằng 2025–2026.
"""
from __future__ import annotations

from dataclasses import dataclass, field

# ---------------------------------------------------------------------------
# Món hàng: (tên, giá_min_k, giá_max_k, bán_theo_cân)
# ---------------------------------------------------------------------------
CAFE_ITEMS = [
    ("Cà phê đen đá", 18, 35, False), ("Cà phê sữa đá", 22, 39, False),
    ("Bạc xỉu", 25, 45, False), ("Cà phê muối", 28, 45, False),
    ("Cà phê cốt dừa", 35, 55, False), ("Espresso", 30, 50, False),
    ("Cappuccino nóng", 45, 65, False), ("Latte đá", 45, 65, False),
    ("Trà đào cam sả", 35, 55, False), ("Trà vải hoa hồng", 35, 55, False),
    ("Trà sữa trân châu đường đen", 30, 50, False), ("Trà xanh matcha latte", 40, 60, False),
    ("Sinh tố bơ", 35, 55, False), ("Sinh tố xoài", 35, 50, False),
    ("Nước cam ép", 30, 45, False), ("Nước ép dưa hấu", 25, 40, False),
    ("Cacao đá", 30, 45, False), ("Sữa chua đánh đá", 25, 35, False),
    ("Trà chanh giã tay", 20, 30, False), ("Nước dừa tươi", 25, 35, False),
    ("Bánh mì que pate", 10, 20, False), ("Bánh croissant bơ", 25, 40, False),
    ("Bánh tiramisu", 35, 55, False), ("Hướng dương rang", 10, 20, False),
    ("Topping thạch cà phê", 5, 10, False), ("Thêm shot espresso", 10, 15, False),
]

RESTAURANT_ITEMS = [
    ("Phở bò tái chín", 45, 75, False), ("Phở gà ta", 45, 70, False),
    ("Bún chả Hà Nội", 40, 65, False), ("Bún bò Huế đặc biệt", 50, 80, False),
    ("Bún riêu cua", 35, 55, False), ("Cơm tấm sườn bì chả", 40, 70, False),
    ("Cơm gà xối mỡ", 40, 65, False), ("Mì Quảng tôm thịt", 40, 60, False),
    ("Hủ tiếu Nam Vang", 45, 70, False), ("Bánh xèo miền Tây", 40, 80, False),
    ("Gỏi cuốn tôm thịt (đĩa)", 30, 50, False), ("Nem rán (đĩa)", 40, 70, False),
    ("Rau muống xào tỏi", 30, 50, False), ("Cải thìa xào nấm", 35, 55, False),
    ("Canh chua cá lóc", 60, 120, False), ("Cá kho tộ", 70, 140, False),
    ("Gà nướng mật ong (nửa con)", 150, 250, False), ("Lẩu thái hải sản", 250, 450, False),
    ("Lẩu gà lá é", 220, 380, False), ("Sườn nướng than hoa", 90, 160, False),
    ("Mực chiên nước mắm", 120, 200, False), ("Đậu hũ chiên sả", 35, 55, False),
    ("Cơm trắng", 5, 15, False), ("Thêm bánh phở", 5, 10, False),
    ("Bia lon", 18, 30, False), ("Nước ngọt lon", 15, 25, False),
    ("Trà đá", 3, 5, False), ("Khăn lạnh", 2, 3, False),
    ("Nước suối", 8, 15, False), ("Rượu nếp (chai)", 80, 150, False),
]

SUPERMARKET_ITEMS = [
    ("Gạo thơm ST25 túi 5kg", 150, 220, False), ("Nước mắm cá cơm 500ml", 35, 80, False),
    ("Dầu ăn đậu nành 1L", 45, 65, False), ("Đường cát trắng 1kg", 22, 32, False),
    ("Mì ăn liền tôm chua cay gói 75g", 4, 8, False), ("Sữa tươi tiệt trùng 1L", 30, 42, False),
    ("Sữa chua có đường hộp 100g", 6, 9, False), ("Trứng gà hộp 10 quả", 28, 42, False),
    ("Nước tương đậu nành 500ml", 15, 30, False), ("Hạt nêm vị heo 400g", 30, 45, False),
    ("Nước rửa chén hương chanh 750ml", 25, 45, False), ("Bột giặt 3kg", 120, 190, False),
    ("Nước xả vải túi 1.5L", 60, 110, False), ("Kem đánh răng 180g", 25, 45, False),
    ("Dầu gội đầu 650ml", 90, 180, False), ("Giấy vệ sinh lốc 10 cuộn", 55, 95, False),
    ("Khăn giấy rút hộp", 20, 35, False), ("Bánh quy bơ hộp 300g", 45, 90, False),
    ("Snack khoai tây vị tảo biển", 10, 25, False), ("Nước suối chai 500ml", 4, 7, False),
    ("Nước tăng lực lon 250ml", 10, 14, False), ("Cà phê hoà tan hộp 18 gói", 45, 70, False),
    ("Thịt heo ba chỉ", 140, 190, True), ("Thịt bò thăn", 280, 380, True),
    ("Cá basa phi lê", 70, 110, True), ("Ức gà phi lê", 75, 110, True),
    ("Cải ngọt", 25, 40, True), ("Cà chua", 25, 45, True),
    ("Khoai tây Đà Lạt", 25, 40, True), ("Chuối già Nam Mỹ", 25, 35, True),
    ("Táo Envy nhập khẩu", 120, 220, True), ("Cam sành", 25, 45, True),
    ("Túi đựng phân huỷ sinh học", 0.5, 2, False),
]

CONVENIENCE_ITEMS = [
    ("Bánh mì sandwich trứng", 20, 30, False), ("Cơm nắm cá ngừ", 15, 25, False),
    ("Xúc xích nướng", 12, 20, False), ("Mì ly ăn liền", 12, 20, False),
    ("Sữa tươi hộp 180ml", 8, 12, False), ("Trà xanh chai 455ml", 10, 13, False),
    ("Nước suối chai 500ml", 5, 8, False), ("Cà phê lon 235ml", 12, 18, False),
    ("Kẹo cao su vỉ", 8, 15, False), ("Bánh bông lan gói", 6, 12, False),
    ("Kem que socola", 10, 18, False), ("Khẩu trang hộp 10 cái", 15, 30, False),
    ("Pin AA vỉ 2 viên", 18, 35, False), ("Sạc cáp USB-C", 60, 120, False),
    ("Nước tăng lực lon 330ml", 12, 15, False), ("Bia lon 330ml", 15, 22, False),
    ("Snack bắp nướng bơ", 8, 15, False), ("Xôi gà xé", 20, 30, False),
]

# ---------------------------------------------------------------------------
# Cửa hàng
# ---------------------------------------------------------------------------
STORE_TYPES = {
    #  loại      : (danh mục chi tiêu, danh sách món, số món min-max)
    "cafe":        ("food_and_drink", CAFE_ITEMS, (1, 6)),
    "restaurant":  ("food_and_drink", RESTAURANT_ITEMS, (2, 10)),
    "supermarket": ("groceries", SUPERMARKET_ITEMS, (3, 18)),
    "convenience": ("groceries", CONVENIENCE_ITEMS, (1, 6)),
}

MERCHANT_NAMES = {
    "cafe": [
        "Cà Phê Gió Chiều", "Cafe Mộc Lan", "Cà Phê Phố Cũ", "Nhà Cà Phê Mây Trắng",
        "Cà Phê Sân Thượng", "Tiệm Cà Phê Hạt Nắng", "Cafe Góc Nhỏ", "Cà Phê Muối Bà Tư",
    ],
    "restaurant": [
        "Quán Phở Hương Cũ", "Bún Chả Hàng Mây", "Cơm Tấm Sài Gòn Xưa", "Nhà Hàng Lá Chuối",
        "Quán Lẩu Bếp Lửa", "Bún Bò Huế O Thoa", "Quán Ăn Gia Đình Bảy Hiền", "Hủ Tiếu Nam Vang Kim Thành",
    ],
    "supermarket": [
        "Siêu Thị Mini An Phú", "Siêu Thị Thành Đạt", "Mart Xanh Phú Mỹ", "Siêu Thị Gia Đình Hoà Bình",
        "Chợ Sạch Bình Minh",
    ],
    "convenience": [
        "Cửa Hàng Tiện Lợi 24h Sao Mai", "Tiện Lợi Nhanh Plus", "Minimart Ngã Tư",
    ],
}

STREETS = [
    "Nguyễn Trãi", "Lê Lợi", "Trần Hưng Đạo", "Hai Bà Trưng", "Lý Thường Kiệt", "Nguyễn Huệ",
    "Phan Đình Phùng", "Võ Văn Tần", "Cách Mạng Tháng Tám", "Điện Biên Phủ", "Hoàng Diệu",
    "Nguyễn Thị Minh Khai", "Pasteur", "Lê Văn Sỹ", "Phạm Ngũ Lão", "Bạch Đằng", "Quang Trung",
]
DISTRICTS = [
    ("Quận 1", "TP. Hồ Chí Minh"), ("Quận 3", "TP. Hồ Chí Minh"), ("Quận Bình Thạnh", "TP. Hồ Chí Minh"),
    ("TP. Thủ Đức", "TP. Hồ Chí Minh"), ("Quận Hoàn Kiếm", "Hà Nội"), ("Quận Đống Đa", "Hà Nội"),
    ("Quận Cầu Giấy", "Hà Nội"), ("Quận Hải Châu", "Đà Nẵng"), ("Quận Ninh Kiều", "Cần Thơ"),
]

# Mã phương thức thanh toán trong nhãn -> các cách in trên hoá đơn
PAYMENT_METHODS = {
    "cash": ["Tiền mặt", "TIỀN MẶT", "Tiền mặt (VND)"],
    "card": ["Thẻ ATM/Visa", "Thẻ ngân hàng", "Quẹt thẻ", "Thẻ tín dụng"],
    "bank_transfer": ["Chuyển khoản", "Chuyển khoản QR", "CK ngân hàng"],
    "e_wallet": ["Ví điện tử", "Ví MoMo", "ZaloPay", "VNPay QR", "ShopeePay"],
}
PAYMENT_WEIGHTS = {"cash": 0.4, "card": 0.15, "bank_transfer": 0.3, "e_wallet": 0.15}

TITLES = {
    "cafe": ["PHIẾU THANH TOÁN", "HÓA ĐƠN", "BILL", "PHIẾU TÍNH TIỀN"],
    "restaurant": ["PHIẾU THANH TOÁN", "HÓA ĐƠN THANH TOÁN", "PHIẾU TÍNH TIỀN", "HOÁ ĐƠN"],
    "supermarket": ["HÓA ĐƠN BÁN LẺ", "PHIẾU MUA HÀNG", "HOÁ ĐƠN BÁN HÀNG"],
    "convenience": ["HÓA ĐƠN BÁN LẺ", "PHIẾU THANH TOÁN"],
}

FOOTERS = [
    "Cảm ơn quý khách - Hẹn gặp lại!", "Xin cảm ơn và hẹn gặp lại quý khách",
    "Cảm ơn quý khách đã ủng hộ!", "Giá đã bao gồm thuế VAT", "Hàng mua rồi miễn đổi trả",
    "Vui lòng kiểm tra hàng trước khi rời quầy", "Hotline góp ý: 1900 xxxx",
]


@dataclass
class Merchant:
    name: str
    store_type: str
    category: str
    address: str
    phone: str
    # phong cách in cố định cho mỗi cửa hàng (hoá đơn cùng 1 quán thì giống nhau)
    style: dict = field(default_factory=dict)
