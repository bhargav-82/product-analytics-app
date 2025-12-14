import pymongo
import pandas as pd

def get_db(db_name='product_analytics', uri='mongodb://localhost:27017/'):
    """Establishes a connection to the MongoDB database."""
    try:
        client = pymongo.MongoClient(uri)
        db = client[db_name]
        return db
    except Exception as e:
        print(f"Error connecting to MongoDB: {e}")
        return None

def get_collection(collection_name='products'):
    """Returns the specified collection object."""
    db = get_db()
    if db is not None:
        return db[collection_name]
    return None

def get_data_as_dataframe(collection_name='products'):
    """Fetches data from MongoDB and returns it as a Pandas DataFrame."""
    collection = get_collection(collection_name)
    if collection is None:
        return pd.DataFrame()
    
    # Exclude _id to keep things clean for pandas unless needed
    data = list(collection.find({}, {'_id': 0}))
    return pd.DataFrame(data)
