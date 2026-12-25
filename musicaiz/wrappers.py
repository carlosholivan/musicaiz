import os
import time
from concurrent.futures import ProcessPoolExecutor
from itertools import repeat
from typing import Union, List, Any
from pathlib import Path


from musicaiz import utils


def multiprocess_path(
    func,
    path: Union[List[str], Path],
    args: Union[List[Any], None] = None,
    n_jobs=None
) -> List[Any]:
    files = path if isinstance(path, list) else utils.get_list_files_path(path)
    # unlike multiprocessing.Pool, it raises an error if a process cannot start
    with ProcessPoolExecutor(n_jobs or os.cpu_count()) as pool:
        return list(pool.map(func, files, *(repeat(arg) for arg in args or ())))


def timeis(func):
  
    def wrap(*args, **kwargs):
        start = time.time()
        result = func(*args, **kwargs)
        end = time.time()
          
        print(f"Processing time for method {func.__name__}: {end-start} sec")
        return result
    return wrap