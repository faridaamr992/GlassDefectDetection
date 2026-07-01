import cv2
import numpy as np
import random
import os


class CopyPasteAugmentor:

    def __init__(
        self,
        image_path,
        output_dir,
        num_variations=20
    ):

        self.image = cv2.imread(image_path)

        if self.image is None:
            raise ValueError(f"Could not load image: {image_path}")

        self.output_dir = output_dir
        self.num_variations = num_variations

        os.makedirs(output_dir, exist_ok=True)

        self.mask = self.draw_mask()

        self.glass_mask = self.draw_glass_mask()

        self.patch, self.patch_mask = self.extract_patch()

    ##############################################################
    # Draw Mask
    ##############################################################

    def draw_mask(self):

        drawing = False

        mask = np.zeros(self.image.shape[:2], dtype=np.uint8)

        display = self.image.copy()

        brush_size = 8

        def mouse(event, x, y, flags, param):

            nonlocal drawing

            if event == cv2.EVENT_LBUTTONDOWN:
                drawing = True

            elif event == cv2.EVENT_MOUSEMOVE:

                if drawing:

                    cv2.circle(
                        mask,
                        (x, y),
                        brush_size,
                        255,
                        -1
                    )

                    cv2.circle(
                        display,
                        (x, y),
                        brush_size,
                        (0, 255, 0),
                        -1
                    )

            elif event == cv2.EVENT_LBUTTONUP:

                drawing = False

        cv2.namedWindow("Draw Defect")

        cv2.setMouseCallback(
            "Draw Defect",
            mouse
        )

        print("--------------------------------------")
        print("Paint over the defect.")
        print("Press S when finished.")
        print("Press R to reset.")
        print("Press ESC to quit.")
        print("--------------------------------------")

        while True:

            cv2.imshow(
                "Draw Defect",
                display
            )

            key = cv2.waitKey(1) & 0xFF

            if key == ord("s"):

                break

            elif key == ord("r"):

                mask[:] = 0

                display = self.image.copy()

            elif key == 27:

                cv2.destroyAllWindows()

                raise SystemExit

        cv2.destroyAllWindows()

        return mask

    ##############################################################
    # Extract Patch
    ##############################################################

    def extract_patch(self):

        contours, _ = cv2.findContours(
            self.mask,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )

        if len(contours) == 0:

            raise ValueError("No defect was selected.")

        x, y, w, h = cv2.boundingRect(
            max(contours, key=cv2.contourArea)
        )

        patch = self.image[
            y:y+h,
            x:x+w
        ].copy()

        patch_mask = self.mask[
            y:y+h,
            x:x+w
        ].copy()

        return patch, patch_mask
    
    ##############################################################
# Draw Glass Mask
##############################################################

    def draw_glass_mask(self):

        drawing = False

        mask = np.zeros(self.image.shape[:2], dtype=np.uint8)

        display = self.image.copy()

        brush_size = 15

        def mouse(event, x, y, flags, param):

            nonlocal drawing

            if event == cv2.EVENT_LBUTTONDOWN:
                drawing = True

            elif event == cv2.EVENT_MOUSEMOVE:

                if drawing:

                    cv2.circle(mask, (x, y), brush_size, 255, -1)
                    cv2.circle(display, (x, y), brush_size, (255, 0, 0), -1)

            elif event == cv2.EVENT_LBUTTONUP:

                drawing = False

        cv2.namedWindow("Draw Glass")

        cv2.setMouseCallback(
            "Draw Glass",
            mouse
        )

        print("--------------------------------")
        print("Paint the GLASS area.")
        print("Press S when finished.")
        print("Press R to reset.")
        print("--------------------------------")

        while True:

            cv2.imshow("Draw Glass", display)

            key = cv2.waitKey(1) & 0xFF

            if key == ord("s"):
                break

            elif key == ord("r"):

                mask[:] = 0
                display = self.image.copy()

        cv2.destroyAllWindows()

        return mask

        ##############################################################
        # Random Transform
        ##############################################################

    def random_transform(
        self,
        patch,
        mask
    ):

        if random.random() < 0.5:

            patch = cv2.flip(
                patch,
                1
            )

            mask = cv2.flip(
                mask,
                1
            )

        scale = random.uniform(
            0.8,
            1.2
        )

        new_w = max(
            1,
            int(patch.shape[1] * scale)
        )

        new_h = max(
            1,
            int(patch.shape[0] * scale)
        )

        patch = cv2.resize(
            patch,
            (new_w, new_h),
            interpolation=cv2.INTER_LINEAR
        )

        mask = cv2.resize(
            mask,
            (new_w, new_h),
            interpolation=cv2.INTER_NEAREST
        )

        angle = random.uniform(
            -20,
            20
        )

        center = (
            new_w // 2,
            new_h // 2
        )

        matrix = cv2.getRotationMatrix2D(
            center,
            angle,
            1.0
        )

        patch = cv2.warpAffine(
            patch,
            matrix,
            (new_w, new_h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT
        )

        mask = cv2.warpAffine(
            mask,
            matrix,
            (new_w, new_h),
            flags=cv2.INTER_NEAREST,
            borderValue=0
        )

        return patch, mask              
            ##############################################################
    # Paste Patch Using Mask
    ##############################################################

    def paste_patch(
        self,
        image,
        patch,
        mask,
        x,
        y
    ):

        h, w = patch.shape[:2]

        roi = image[y:y+h, x:x+w]

        roi_mask = mask > 0

        roi[roi_mask] = patch[roi_mask]

        image[y:y+h, x:x+w] = roi

        return image
    ##############################################################
    # Remove Defect
    ##############################################################

    def remove_defect(self, image):

        return cv2.inpaint(
            image,
            self.mask,
            5,
            cv2.INPAINT_TELEA
        )
    
    ##############################################################
# Find Valid Paste Position
##############################################################

    def get_random_location(self, patch_mask):

        ph, pw = patch_mask.shape

        img_h, img_w = self.image.shape[:2]

        ys, xs = np.where(self.glass_mask > 0)

        for _ in range(200):

            idx = random.randint(0, len(xs)-1)

            x = xs[idx]
            y = ys[idx]

            x -= pw // 2
            y -= ph // 2

            if x < 0 or y < 0:
                continue

            if x + pw >= img_w:
                continue

            if y + ph >= img_h:
                continue

            glass_roi = self.glass_mask[
                y:y+ph,
                x:x+pw
            ]

            if np.all(glass_roi[patch_mask > 0] > 0):

                return x, y

        return None

        ##############################################################
        # Augmentation
        ##############################################################

    ##############################################################
# Augmentation
##############################################################

    def augment(self):

        for i in range(self.num_variations):

            # -----------------------------
            # Choose augmentation type
            # -----------------------------
            mode = random.choice([
                "remove",
                "single",
                "double",
                "triple"
            ])

            # -----------------------------
            # Remove defect completely
            # -----------------------------
            if mode == "remove":

                augmented = self.remove_defect(
                    self.image.copy()
                )

                filename = os.path.join(
                    self.output_dir,
                    f"{mode}_{i+1}.jpg"
                )

                cv2.imwrite(filename, augmented)

                print(f"Saved: {filename}")

                continue

            # -----------------------------
            # Start from original image
            # -----------------------------
            augmented = self.image.copy()

            # Original defect is already occupied
            occupied = self.mask.copy()

            # -----------------------------
            # Decide how many NEW defects
            # to add
            # -----------------------------
            if mode == "single":
                copies = 0

            elif mode == "double":
                copies = 1

            else:           # triple
                copies = 2

            # -----------------------------
            # Paste new defects
            # -----------------------------
            for _ in range(copies):

                patch, patch_mask = self.random_transform(
                    self.patch.copy(),
                    self.patch_mask.copy()
                )

                ph, pw = patch.shape[:2]

                if ph >= self.image.shape[0] or pw >= self.image.shape[1]:
                    continue

                location = self.get_random_location(
                    patch_mask
                )

                if location is None:
                    continue

                random_x, random_y = location

                current = occupied[
                    random_y:random_y+ph,
                    random_x:random_x+pw
                ]

                # Skip if overlapping another defect
                if np.any(current[patch_mask > 0] > 0):
                    continue

                augmented = self.paste_patch(
                    augmented,
                    patch,
                    patch_mask,
                    random_x,
                    random_y
                )

                # Update occupied mask
                occupied[
                    random_y:random_y+ph,
                    random_x:random_x+pw
                ][patch_mask > 0] = 255

            # -----------------------------
            # Save result
            # -----------------------------
            filename = os.path.join(
                self.output_dir,
                f"{mode}_{i+1}.jpg"
            )

            cv2.imwrite(
                filename,
                augmented
            )

            print(f"Saved: {filename}")
##############################################################
# Main
##############################################################

if __name__ == "__main__":

    augmentor = CopyPasteAugmentor(
        image_path="/home/farida/GlassDefectDetection/Assets/1.jpeg",
        output_dir="/home/farida/GlassDefectDetection/Assets/augmented_images",
        num_variations=10
    )

    augmentor.augment()