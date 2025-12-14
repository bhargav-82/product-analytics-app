import requests
from db import get_collection

API_URL = "https://dummyjson.com/products?limit=100"

def fetch_products():
    """Fetches products from the DummyJSON API."""
    try:
        response = requests.get(API_URL, timeout=10) # Added timeout
        
        if response.status_code == 200:
            data = response.json()
            return data.get('products', [])
        
        elif response.status_code == 400:
            print("Error 400: Bad Request. Please check the API URL or parameters.")
        elif response.status_code == 401:
            print("Error 401: Unauthorized. Please check your API keys.")
        elif response.status_code == 403:
            print("Error 403: Forbidden. You do not have access to this resource.")
        elif response.status_code == 404:
            print("Error 404: Not Found. The requested resource could not be found.")
        elif response.status_code == 500:
            print("Error 500: Internal Server Error. The API server encountered an error.")
        elif response.status_code == 502:
            print("Error 502: Bad Gateway. Received an invalid response from the upstream server.")
        elif response.status_code == 503:
            print("Error 503: Service Unavailable. The server is currently unable to handle the request.")
        elif response.status_code == 504:
            print("Error 504: Gateway Timeout. The server took too long to respond.")
        else:
            print(f"Error {response.status_code}: Unexpected error occurred.")
            
        return []

    except requests.exceptions.Timeout:
        print("Error: The request timed out.")
        return []
    except requests.exceptions.ConnectionError:
        print("Error: Connection Error. Please check your internet connection.")
        return []
    except requests.exceptions.RequestException as e:
        print(f"Error fetching data from API: {e}")
        return []

def save_products(products):
    """Saves products to MongoDB, upserting by ID."""
    collection = get_collection()
    if collection is None:
        print("Could not connect to database.")
        return

    if not products:
        print("No products to save.")
        return

    count = 0
    for product in products:
        # Upsert: Update if exists, Insert if not
        collection.update_one(
            {'id': product['id']},
            {'$set': product},
            upsert=True
        )
        count += 1
    
    print(f"Successfully processed {count} products.")

if __name__ == "__main__":
    print("Starting data ingestion...")
    products = fetch_products()
    if products:
        print(f"Fetched {len(products)} products from API.")
        save_products(products)
    else:
        print("Failed to fetch products.")
