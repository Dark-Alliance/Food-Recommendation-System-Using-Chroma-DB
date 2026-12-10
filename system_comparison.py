"""Compare similarity search, filtered search, and a RAG-style reply.

Run:

    python system_comparison.py

The dish file is FoodDataSet.json next to this script. Section 3 fills a
fixed paragraph with the retrieved dish names. That paragraph does not call
IBM Granite. The live retrieve-then-generate chatbot is enhanced_rag_chatbot.py.

The first run downloads the all-MiniLM-L6-v2 embedding model from Hugging Face.
Chroma keeps the vectors in memory for this process only.
"""

from shared_functions import *
import time

def template_rag_reply(results):
    """Fill the demo paragraph from retrieved dishes.

    This is not a model call. enhanced_rag_chatbot.py is the script that
    sends the same kind of context to Granite when credentials are set.
    """
    if not results:
        return "No dishes matched this query, so there is nothing to recommend."

    top = results[0]
    reply = "Perfect! I found some excellent chocolate dessert options for you. "
    reply += (
        f"I'd highly recommend the {top['food_name']} - "
        f"it's a {top['similarity_score']*100:.0f}% match "
    )
    reply += "and offers that sweet, rich flavor you're craving. "
    if top.get("cuisine_type") == "American":
        reply += "American desserts are perfect for chocolate lovers! "
    reply += f"At {top['food_calories_per_serving']} calories, it's a delightful treat. "
    if len(results) > 1:
        reply += f"You might also enjoy {results[1]['food_name']} as an alternative."
    return reply

def main():
    """Compare all three search systems with the same query"""
    print("🔬 FOOD SEARCH SYSTEMS COMPARISON")
    print("=" * 50)
    
    # DEFAULT_DATA_PATH is the JSON beside shared_functions.py, not the
    # shell's current folder.
    food_items = load_food_data()
    if not food_items:
        print("❌ Could not load the food dataset.")
        print(f"   Expected FoodDataSet.json at: {DEFAULT_DATA_PATH}")
        return
    
    # Create collections for each system
    interactive_collection = create_similarity_search_collection("comparison_interactive")
    advanced_collection = create_similarity_search_collection("comparison_advanced")
    rag_collection = create_similarity_search_collection("comparison_rag")
    
    # Populate all collections
    populate_similarity_collection(interactive_collection, food_items)
    populate_similarity_collection(advanced_collection, food_items)
    populate_similarity_collection(rag_collection, food_items)
    
    # Test query
    test_query = "chocolate dessert"
    
    print(f"\n🔍 Testing query: '{test_query}'")
    print("=" * 50)
    
    # System 1: Interactive Search Style
    print("\n1️⃣ INTERACTIVE SEARCH APPROACH:")
    print("-" * 30)
    start_time = time.time()
    interactive_results = perform_similarity_search(interactive_collection, test_query, 3)
    interactive_time = time.time() - start_time
    
    if not interactive_results:
        print("No matching dishes.")
    for i, result in enumerate(interactive_results, 1):
        print(f"{i}. {result['food_name']} ({result['similarity_score']*100:.1f}% match)")
        print(f"   {result['food_description']}")
    print(f"⏱️ Response time: {interactive_time:.3f} seconds")
    
    # System 2: Advanced Search Style
    print("\n2️⃣ ADVANCED SEARCH APPROACH:")
    print("-" * 30)
    start_time = time.time()
    
    # Show basic search
    basic_results = perform_similarity_search(advanced_collection, test_query, 3)
    print("📋 Basic results:")
    if not basic_results:
        print("   No matching dishes.")
    for i, result in enumerate(basic_results, 1):
        print(f"   {i}. {result['food_name']} - {result['cuisine_type']} ({result['food_calories_per_serving']} cal)")
    
    # Show filtered search
    spicy_results = perform_filtered_similarity_search(
        advanced_collection, test_query, cuisine_filter="Indian", n_results=2
    )
    print("🌶️ Filtered for Indian cuisine:")
    if not spicy_results:
        print("   No dishes matched this cuisine filter.")
    for i, result in enumerate(spicy_results, 1):
        print(f"   {i}. {result['food_name']} ({result['similarity_score']*100:.1f}% match)")
    
    advanced_time = time.time() - start_time
    print(f"⏱️ Response time: {advanced_time:.3f} seconds")
    
    # System 3: RAG Chatbot Style
    print("\n3️⃣ RAG CHATBOT APPROACH:")
    print("-" * 30)
    start_time = time.time()
    
    rag_results = perform_similarity_search(rag_collection, test_query, 3)

    # Template only. An empty or single-hit list used to index [0] and [1]
    # and crash. Live Granite answers stay in enhanced_rag_chatbot.py.
    print("   Template reply from retrieved dishes (no LLM call).")
    rag_response = template_rag_reply(rag_results)
    
    print(f"🤖 Bot: {rag_response}")
    
    rag_time = time.time() - start_time
    print(f"⏱️ Response time: {rag_time:.3f} seconds")
    
    # Comparison Summary
    print("\n📊 SYSTEM COMPARISON SUMMARY:")
    print("=" * 50)
    print("Interactive Search:")
    print("  ✅ Fast and simple")
    print("  ✅ Direct results display")
    print("  ❌ Limited context")
    
    print("\nAdvanced Search:")
    print("  ✅ Powerful filtering options")
    print("  ✅ Multiple search modes")
    print("  ✅ Precise control")
    print("  ❌ Requires user to know filter options")
    
    print("\nRAG Chatbot:")
    print("  ✅ Natural language interaction")
    print("  ✅ Contextual explanations")
    print("  ✅ Conversational experience")
    print("  ❌ More complex implementation")
    
    print(f"\n⏱️ Performance Comparison:")
    print(f"  Interactive: {interactive_time:.3f}s")
    print(f"  Advanced: {advanced_time:.3f}s")
    print(f"  RAG Chatbot: {rag_time:.3f}s")

if __name__ == "__main__":
    main()
