
import cv2
import matplotlib.pyplot as plt


def show_detection(image, edges, profile):
    # Convert original image to RGB
    rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))

    # Original photograph
    axes[0].imshow(rgb_image)
    axes[0].set_title("Original Image")
    axes[0].axis("off")

    # Filtered candidate edges
    axes[1].imshow(edges, cmap="gray")
    axes[1].set_title("Candidate Edges")
    axes[1].axis("off")

    # Original image with reconstructed blade profile
    axes[2].imshow(rgb_image)

    if len(profile) > 0:
        axes[2].plot(
            profile[:, 0],
            profile[:, 1],
            color="yellow",
            linewidth=1.5
        )

    axes[2].set_title("DP Blade Profile")
    axes[2].axis("off")

    plt.tight_layout()
    plt.show()





