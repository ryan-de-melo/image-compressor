import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
from PIL.Image import Image as PILImage
from numpy._typing import NDArray

def load_image(path: str) -> NDArray[np.float64]:
    img: PILImage = Image.open(path).convert("L")    # load image in grayscale
    return np.array(img, dtype = np.float64)         # convert image to numpy matrix

def calculate_svd(matrix):
    U, S, V_t = np.linalg.svd(matrix, full_matrices=False)
    return U, S, V_t

def testing_compression():
    k = 75      # 75 me parece um valor que a imagem comeca a ganhar detalhes

    test_img = load_image("../data/IMG_20240306_220200_757.jpg")
    U, S, V_t = calculate_svd(test_img)
    U_k = U[:, :k]
    S_k = np.diag(S[:k])
    V_k = V_t[:k, :]
    
    A_k = U_k @ S_k @ V_k


    plt.figure(figsize=(11, 5))

    plt.subplot(1, 2, 1)
    plt.title("Original")
    plt.imshow(test_img, cmap="gray")
    plt.axis("off")

    plt.subplot(1, 2, 2)
    plt.title(f"Comprimida (k={k})")
    plt.imshow(A_k, cmap="gray")
    plt.axis("off")

    plt.show()

    plt.savefig(f"comprimida_{k}.png", bbox_inches="tight")
    plt.close()

    

def main() -> None:
    test_img: NDArray[np.float64] = load_image("../data/IMG_20240306_220200_757.jpg")
    print(test_img.shape)
    U, S, V_t = calculate_svd(test_img)
    print(S.shape)


if __name__ == "__main__":
    testing_compression()
