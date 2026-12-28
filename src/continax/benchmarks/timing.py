import time


def timer():
    def wrapper(func):
        t = time.time()
        func()
        tf = time.time() - t
        print(f"{tf:.4f}s elapsed")

    return wrapper
