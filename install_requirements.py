"""
====================================================
  مثبّت المتطلبات — نظام الحضور الذكي
  install_requirements.py
====================================================
  شغّله مرة واحدة قبل تشغيل التطبيق:
      python install_requirements.py
====================================================
"""

import subprocess
import sys

# ── قائمة المكاتب المطلوبة ──────────────────────────────────
PACKAGES = [
    # الأساسية
    ("opencv-python",       "cv2"),
    ("numpy",               "numpy"),
    ("pillow",              "PIL"),

    # الذكاء الاصطناعي
    ("deepface",            "deepface"),
    ("tf-keras",            None),          # مطلوبة من DeepFace مع TF2
    ("tensorflow",          None),          # أو tensorflow-cpu لو مفيش GPU

    # تصنيف
    ("scikit-learn",        "sklearn"),

    # قاعدة البيانات (مدمجة في بايثون — للتأكيد فقط)
    # sqlite3 مدمجة، مش محتاج تنزيلها

    # اختيارية للتطوير
    ("tqdm",                "tqdm"),
]

# ── ألوان الطرفية ───────────────────────────────────────────
GREEN  = "\033[92m"
RED    = "\033[91m"
YELLOW = "\033[93m"
CYAN   = "\033[96m"
RESET  = "\033[0m"
BOLD   = "\033[1m"

def install(package_name: str) -> bool:
    """تثبيت مكتبة واحدة وإرجاع True لو نجح."""
    try:
        subprocess.check_call(
            [sys.executable, "-m", "pip", "install", "--upgrade", "-q", package_name],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL
        )
        return True
    except subprocess.CalledProcessError:
        return False

def check_importable(import_name: str) -> bool:
    """تحقق إن المكتبة قابلة للاستيراد."""
    try:
        __import__(import_name)
        return True
    except ImportError:
        return False

def main():
    print(f"\n{BOLD}{CYAN}{'='*52}{RESET}")
    print(f"{BOLD}{CYAN}   مثبّت المتطلبات — نظام الحضور الذكي{RESET}")
    print(f"{BOLD}{CYAN}{'='*52}{RESET}\n")

    success_list = []
    failed_list  = []

    for pkg_name, import_name in PACKAGES:
        print(f"  {YELLOW}⏳ جاري تثبيت:{RESET}  {pkg_name:<25}", end="", flush=True)

        ok = install(pkg_name)

        # تحقق إضافي بالاستيراد لو في اسم استيراد
        if ok and import_name:
            ok = check_importable(import_name)

        if ok:
            print(f"{GREEN}✅ تم{RESET}")
            success_list.append(pkg_name)
        else:
            print(f"{RED}❌ فشل{RESET}")
            failed_list.append(pkg_name)

    # ── ملخص ────────────────────────────────────────────────
    print(f"\n{BOLD}{'='*52}{RESET}")
    print(f"{BOLD}  النتيجة:{RESET}")
    print(f"  {GREEN}✅ نجح   : {len(success_list)} مكتبة{RESET}")

    if failed_list:
        print(f"  {RED}❌ فشل   : {len(failed_list)} مكتبة{RESET}")
        print(f"\n  {RED}المكاتب اللي فشلت:{RESET}")
        for pkg in failed_list:
            print(f"    - {pkg}")
        print(f"\n  {YELLOW}💡 جرّب تثبّتها يدويًا:{RESET}")
        for pkg in failed_list:
            print(f"    pip install {pkg}")
    else:
        print(f"\n  {GREEN}{BOLD}🎉 كل المكاتب اتثبتت بنجاح!{RESET}")
        print(f"  {CYAN}➡️  دلوقتي شغّل: python attendance_desktop.py{RESET}")

    print(f"{BOLD}{'='*52}{RESET}\n")

if __name__ == "__main__":
    main()
