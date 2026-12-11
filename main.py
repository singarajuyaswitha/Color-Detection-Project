import cv2
import numpy as np
import csv

# 1. Load image
img = cv2.imread("sample.jpg")

if img is None:
    print("Error: sample.jpg not found!")
    exit()

# 2. Load colors from CSV
colors = []

try:
    with open("colors.csv", "r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)

        if reader.fieldnames is None:
            print("Error: CSV file is empty!")
            exit()

        # Remove spaces from CSV headers
        reader.fieldnames = [h.strip() for h in reader.fieldnames]

        required = ["color_name", "R", "G", "B"]

        if not all(col in reader.fieldnames for col in required):
            print("CSV headers are incorrect!")
            print("Found headers:", reader.fieldnames)
            exit()

        for row in reader:
            try:
                colors.append({
                    "name": row["color_name"].strip(),
                    "rgb": (
                        int(row["R"]),
                        int(row["G"]),
                        int(row["B"])
                    )
                })
            except (ValueError, TypeError):
                continue

except FileNotFoundError:
    print("Error: colors.csv not found!")
    exit()

if not colors:
    print("No valid colors found in CSV!")
    exit()

print("Successfully loaded", len(colors), "colors!")

# 3. Convert reference colors to LAB
reference_colors = []

for color in colors:

    rgb = np.array([[color["rgb"]]], dtype=np.uint8)

    lab = cv2.cvtColor(
        rgb,
        cv2.COLOR_RGB2LAB
    )[0][0]

    reference_colors.append({
        "name": color["name"],
        "lab": lab.astype(float)
    })

# 4. Load and resize image
height, width = img.shape[:2]

scale = min(800 / width, 600 / height, 1)

img = cv2.resize(
    img,
    (int(width * scale), int(height * scale))
)

display_img = img.copy()


# 5. Color detection function
def detect_color(event, x, y, flags, param):

    global display_img

    if event == cv2.EVENT_LBUTTONDOWN:

        # Select nearby pixels
        y1 = max(0, y - 5)
        y2 = min(img.shape[0], y + 6)

        x1 = max(0, x - 5)
        x2 = min(img.shape[1], x + 6)

        region = img[y1:y2, x1:x2]

        # Median pixel values
        b, g, r = np.median(
            region.reshape(-1, 3),
            axis=0
        )

        r, g, b = int(r), int(g), int(b)

        # Convert RGB to LAB
        pixel_rgb = np.array(
            [[[r, g, b]]],
            dtype=np.uint8
        )

        pixel_lab = cv2.cvtColor(
            pixel_rgb,
            cv2.COLOR_RGB2LAB
        )[0][0].astype(float)

        # Find nearest color
        min_distance = float("inf")
        detected_color = ""

        for color in reference_colors:

            distance = np.linalg.norm(
                pixel_lab - color["lab"]
            )

            if distance < min_distance:
                min_distance = distance
                detected_color = color["name"]

        # HEX value
        hex_value = "#{:02X}{:02X}{:02X}".format(
            r, g, b
        )

        # Print result
        print("\n-----------------------------")
        print("Detected Color:", detected_color)
        print("RGB:", r, g, b)
        print("HEX:", hex_value)
        print("Color Distance:", round(min_distance, 2))
        print("-----------------------------")

        # Display result
        display_img = img.copy()

        cv2.circle(
            display_img,
            (x, y),
            6,
            (255, 255, 255),
            -1
        )

        # Text background
        cv2.rectangle(
            display_img,
            (10, 10),
            (350, 55),
            (0, 0, 0),
            -1
        )

        cv2.putText(
            display_img,
            detected_color,
            (20, 42),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.9,
            (255, 255, 255),
            2
        )


# 6. Create window
cv2.namedWindow(
    "Color Detection",
    cv2.WINDOW_NORMAL
)

cv2.resizeWindow(
    "Color Detection",
    800,
    600
)

cv2.setMouseCallback(
    "Color Detection",
    detect_color
)

# 7. Run application
print("\nColor Detection Started!")
print("Click on any color patch.")
print("Press ESC to exit.")

while True:

    cv2.imshow(
        "Color Detection",
        display_img
    )

    key = cv2.waitKey(1) & 0xFF

    if key == 27:
        break

cv2.destroyAllWindows()

print("Program Closed!")