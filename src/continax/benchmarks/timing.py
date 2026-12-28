import time


def timer(func):
    def wrapper(*args, **kwargs):
        t = time.time()
        result = func(*args, **kwargs)
        tf = time.time() - t
        print(f"{tf:.4f}s elapsed")
        return result

    return wrapper
