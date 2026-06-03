import requests

def main():
    url = "http://localhost:8000/predict"
    try:
        with open("test_canvas.png", "rb") as f:
            files = {"file": ("test_canvas.png", f, "image/png")}
            r = requests.post(url, files=files, timeout=30)
        print(r.status_code)
        try:
            print(r.json())
        except Exception:
            print(r.text)
    except FileNotFoundError:
        print("test_canvas.png not found. Run the image creation step first.")

if __name__ == "__main__":
    main()
