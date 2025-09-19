# sudoku_solver
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from tensorflow.keras.models import load_model
from skimage import filters, transform, measure
from scipy import ndimage

MODEL_PATH = "mnist_mlp_keras.h5"
IMG_PATH = "data/sudoku.png"

def load_and_preprocess_image(img_path):
    img = Image.open(img_path).convert("L") 
    img = np.array(img)


    thresh = filters.threshold_otsu(img)
    binary = img < thresh 

    return binary

def extract_board(binary_img):

    contours = measure.find_contours(binary_img, 0.8)
    max_contour = max(contours, key=lambda x: len(x))

    min_r, min_c = np.min(max_contour, axis=0)
    max_r, max_c = np.max(max_contour, axis=0)

    cropped = binary_img[int(min_r):int(max_r), int(min_c):int(max_c)]

    board = transform.resize(cropped, (450, 450), anti_aliasing=False)
    return board

def split_cells(board):
    cells = []
    step = 50  # 450/9
    for r in range(9):
        for c in range(9):
            cell = board[r*step:(r+1)*step, c*step:(c+1)*step]
            cells.append(cell)
    return cells

def preprocess_cell(cell):

    cell = cell[5:-5, 5:-5]
    if cell.mean() > 0.95:
        return None
    cell = transform.resize(cell, (28, 28), anti_aliasing=False)
    cell = (1.0 - cell).astype("float32") 
    return cell

def classify_cells(cells, model):
    grid = np.zeros((9, 9), dtype=int)
    for i, cell in enumerate(cells):
        r, c = divmod(i, 9)
        processed = preprocess_cell(cell)
        if processed is not None:
            x = processed.reshape(1, 28, 28)
            pred = model.predict(x)
            digit = np.argmax(pred)
            grid[r, c] = digit
        else:
            grid[r, c] = 0
    return grid

def is_valid(board, row, col, num):
    if num in board[row, :]: return False
    if num in board[:, col]: return False
    r0, c0 = 3 * (row//3), 3 * (col//3)
    if num in board[r0:r0+3, c0:c0+3]: return False
    return True

def solve_sudoku(board):
    for row in range(9):
        for col in range(9):
            if board[row, col] == 0:
                for num in range(1, 10):
                    if is_valid(board, row, col, num):
                        board[row, col] = num
                        if solve_sudoku(board):
                            return True
                        board[row, col] = 0
                return False
    return True

if __name__ == "__main__":
    model = load_model(MODEL_PATH)

    binary = load_and_preprocess_image(IMG_PATH)
    board_img = extract_board(binary)
    cells = split_cells(board_img)
    grid = classify_cells(cells, model)

    print("Grid detectado:")
    print(grid)

    if solve_sudoku(grid):
        print("Sudoku resuelto:")
        print(grid)
    else:
        print("No se pudo resolver.")
