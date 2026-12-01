import pandas as pd
from datetime import datetime
import random, string


def generate_timestamped_filename(extension=".csv"):
    """Generate filename with date + 4-digit random string"""
    timestamp = datetime.now().strftime("%Y%m%d")
    random_string = ''.join(random.choices(string.ascii_uppercase + string.digits, k=5))
    filename = f"{timestamp}_{random_string}{extension}"
    print(filename, timestamp, random_string)
    return filename, timestamp, random_string