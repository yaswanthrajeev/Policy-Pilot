import json
import os
import sys

# Ensure the database is accessible
if not os.path.exists("db"):
    print("Error: The 'db' directory does not exist. Make sure you have run the scraper first.")
    sys.exit(1)

from vector_store import VectorStore

def export_scraped_data(output_file="extracted_data_dump.json"):
    print("Loading vector database...")
    vs = VectorStore("db/")
    collection = vs.collection
    
    total_chunks = collection.count()
    print(f"Total chunks stored globally: {total_chunks}")
    
    if total_chunks == 0:
        print("No data found in the 'documents' collection.")
        return
        
    print(f"Extracting all chunks (this may take a moment)...")
    data = collection.get(include=['documents', 'metadatas'])
    
    export_list = []
    
    for i in range(len(data['ids'])):
        chunk_id = data['ids'][i]
        text_content = data['documents'][i]
        metadata = data['metadatas'][i]
        
        # Only focusing on scraped data, which has a 'url' but not a 'user_id'
        if 'user_id' not in metadata:
            export_list.append({
                "id": chunk_id,
                "text_snippet": text_content[:200] + "..." if len(text_content) > 200 else text_content,
                "metadata": metadata,
                "full_text": text_content
            })
            
    print(f"Found {len(export_list)} chunks from the web scraper.")
    
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(export_list, f, indent=4, ensure_ascii=False)
        
    print(f"Successfully exported data to '{output_file}'!")

if __name__ == "__main__":
    export_scraped_data()
