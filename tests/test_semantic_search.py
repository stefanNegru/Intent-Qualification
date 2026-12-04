from src.models import SemanticQuery
from src.search.semantic_search import (
    build_company_text,
    build_query_text,
)


def test_build_query_text():
    query = SemanticQuery(
        description="Companies providing logistics services",
        core_offerings="Freight transportation, warehousing",
        industry="Logistics",
        target_markets="Businesses in Germany",
        business_model=["Service Provider", "B2B"],
    )

    result = build_query_text(query)

    print(result)


def test_build_company_text():
    company = {
        "description": "Provides freight transportation services",
        "core_offerings": ["Freight transportation", "Warehousing"],
        "industry": "Logistics",
        "target_markets": ["Businesses"],
        "business_model": ["Service Provider", "B2B"],
    }

    result = build_company_text(company)

    print(result)


import numpy as np

from src.search.semantic_search import (
    build_company_text,
    build_query_text,
    generate_query_embedding,
    generate_company_embeddings,
    calculate_cosine_similarity,
)


# def test_generate_embeddings_and_calculate_similarity():
#     query = SemanticQuery(
#         description="Companies providing logistics services",
#         core_offerings="Freight transportation, warehousing",
#         industry="Logistics",
#         target_markets="Businesses in Germany",
#         business_model=["Service Provider", "B2B"],
#     )

#     companies = [
#         {
#             "description": "Provides freight transportation services",
#             "core_offerings": ["Freight transportation", "Warehousing"],
#             "industry": "Logistics",
#             "target_markets": "Businesses",
#             "business_model": ["Service Provider", "B2B"],
#         },
#         {
#             "description": "Develops accounting software",
#             "core_offerings": ["Accounting software"],
#             "industry": "Software Development",
#             "target_markets": "Small businesses",
#             "business_model": ["SaaS", "B2B"],
#         },
#     ]

#     query_embedding = generate_query_embedding(query)
#     company_embeddings = generate_company_embeddings(companies)

#     similarities = calculate_cosine_similarity(
#         query_embedding,
#         company_embeddings,
#     )

#     print("\nQuery embedding shape:", query_embedding.shape)
#     print("Company embeddings shape:", company_embeddings.shape)
#     print("Similarity scores:", similarities)

#     assert query_embedding.shape == (384,)
#     assert company_embeddings.shape == (2, 384)
#     assert similarities.shape == (2,)
#     assert np.all(similarities >= -1.0)
#     assert np.all(similarities <= 1.0)
#     assert similarities[0] > similarities[1]




# def test_generate_embeddings_and_calculate_similarity():
#     query = SemanticQuery(
#         description="Companies providing logistics services",
#         core_offerings="Freight transportation, warehousing",
#         industry="Logistics",
#         target_markets="Businesses in Germany",
#         business_model=["Service Provider", "B2B"],
#     )

#     companies = [
#         {
#             "description": "Provides freight transportation and supply chain management services across Europe",
#             "core_offerings": ["Freight transportation", "Supply chain management", "Warehousing"],
#             "industry": "Logistics",
#             "target_markets": "Businesses",
#             "business_model": ["Service Provider", "B2B"],
#             "expected_relevance": "high",
#         },
#         {
#             "description": "Develops cloud-based accounting software for small and medium-sized businesses",
#             "core_offerings": ["Accounting software", "Financial reporting", "Invoicing"],
#             "industry": "Software Development",
#             "target_markets": "Small and medium-sized businesses",
#             "business_model": ["SaaS", "B2B"],
#             "expected_relevance": "none",
#         },
#         {
#             "description": "Operates a network of warehouses and distribution centers for e-commerce companies",
#             "core_offerings": ["Warehousing", "Order fulfillment", "Inventory management"],
#             "industry": "Logistics",
#             "target_markets": "E-commerce businesses",
#             "business_model": ["Service Provider", "B2B"],
#             "expected_relevance": "high",
#         },
#         {
#             "description": "Manufactures electric vehicle batteries for automotive companies",
#             "core_offerings": ["Lithium-ion batteries", "Battery systems", "Energy storage"],
#             "industry": "Battery Manufacturing",
#             "target_markets": "Automotive manufacturers",
#             "business_model": ["Manufacturer", "B2B"],
#             "expected_relevance": "none",
#         },
#         {
#             "description": "Develops transportation management software that helps logistics companies optimize delivery routes and fleet operations",
#             "core_offerings": ["Transportation management software", "Route optimization", "Fleet management"],
#             "industry": "Software Development",
#             "target_markets": "Logistics companies",
#             "business_model": ["SaaS", "B2B"],
#             "expected_relevance": "low",
#         },
#         {
#             "description": "Provides international freight forwarding, customs clearance, and cross-border transportation services",
#             "core_offerings": ["Freight forwarding", "Customs clearance", "International shipping"],
#             "industry": "Logistics",
#             "target_markets": "Importers and exporters",
#             "business_model": ["Service Provider", "B2B"],
#             "expected_relevance": "high",
#         },
#         {
#             "description": "Manufactures industrial conveyor systems and automated sorting equipment for distribution centers",
#             "core_offerings": ["Conveyor systems", "Sorting equipment", "Warehouse automation"],
#             "industry": "Industrial Machinery Manufacturing",
#             "target_markets": "Warehouses and manufacturing companies",
#             "business_model": ["Manufacturer", "B2B"],
#             "expected_relevance": "low",
#         },
#         {
#             "description": "Operates an online marketplace connecting consumers with local restaurants and food delivery couriers",
#             "core_offerings": ["Food delivery", "Online marketplace", "Courier coordination"],
#             "industry": "Food Delivery",
#             "target_markets": "Consumers and restaurants",
#             "business_model": ["Marketplace", "B2C", "B2B"],
#             "expected_relevance": "low",
#         },
#         {
#             "description": "Provides last-mile delivery services for retailers and e-commerce businesses throughout Germany",
#             "core_offerings": ["Last-mile delivery", "Parcel delivery", "Courier services"],
#             "industry": "Logistics",
#             "target_markets": "Retailers and e-commerce businesses",
#             "business_model": ["Service Provider", "B2B"],
#             "expected_relevance": "high",
#         },
#         {
#             "description": "Develops enterprise resource planning software with modules for inventory, procurement, and supply chain management",
#             "core_offerings": ["ERP software", "Inventory management", "Procurement software"],
#             "industry": "Enterprise Software",
#             "target_markets": "Medium and large enterprises",
#             "business_model": ["SaaS", "B2B"],
#             "expected_relevance": "low",
#         },
#         {
#             "description": "Provides passenger transportation services through a fleet of buses operating across Germany",
#             "core_offerings": ["Passenger transportation", "Bus services", "Intercity transport"],
#             "industry": "Transportation",
#             "target_markets": "Individual passengers",
#             "business_model": ["Service Provider", "B2C"],
#             "expected_relevance": "none",
#         },
#         {
#             "description": "Manufactures packaging materials and cardboard boxes for shipping and e-commerce operations",
#             "core_offerings": ["Packaging materials", "Cardboard boxes", "Protective packaging"],
#             "industry": "Packaging Manufacturing",
#             "target_markets": "Manufacturers and retailers",
#             "business_model": ["Manufacturer", "B2B"],
#             "expected_relevance": "none",
#         },
#         {
#             "description": "Provides contract logistics services including warehousing, inventory management, and distribution for industrial clients",
#             "core_offerings": ["Contract logistics", "Warehousing", "Distribution"],
#             "industry": "Logistics",
#             "target_markets": "Industrial companies",
#             "business_model": ["Service Provider", "B2B"],
#             "expected_relevance": "high",
#         },
#         {
#             "description": "Develops artificial intelligence solutions for predicting product demand and optimizing warehouse inventory levels",
#             "core_offerings": ["Demand forecasting", "Inventory optimization", "Predictive analytics"],
#             "industry": "Artificial Intelligence Software",
#             "target_markets": "Retailers and logistics companies",
#             "business_model": ["SaaS", "B2B"],
#             "expected_relevance": "low",
#         },
#         {
#             "description": "Operates a fleet of trucks providing domestic and international road freight transportation",
#             "core_offerings": ["Road freight", "Full truckload transportation", "Partial truckload transportation"],
#             "industry": "Road Transportation",
#             "target_markets": "Manufacturers and distributors",
#             "business_model": ["Service Provider", "B2B"],
#             "expected_relevance": "high",
#         },
#         {
#             "description": "Provides residential and commercial cleaning services in major German cities",
#             "core_offerings": ["Office cleaning", "Residential cleaning", "Facility maintenance"],
#             "industry": "Cleaning Services",
#             "target_markets": "Businesses and households",
#             "business_model": ["Service Provider", "B2C", "B2B"],
#             "expected_relevance": "none",
#         },
#         {
#             "description": "Develops warehouse management systems that help distribution centers track inventory and coordinate shipments",
#             "core_offerings": ["Warehouse management software", "Inventory tracking", "Shipment coordination"],
#             "industry": "Software Development",
#             "target_markets": "Warehouses and distribution centers",
#             "business_model": ["SaaS", "B2B"],
#             "expected_relevance": "low",
#         },
#         {
#             "description": "Provides maritime shipping services and operates container vessels for international cargo transportation",
#             "core_offerings": ["Container shipping", "Maritime freight", "International cargo transport"],
#             "industry": "Maritime Transportation",
#             "target_markets": "Importers and exporters",
#             "business_model": ["Service Provider", "B2B"],
#             "expected_relevance": "high",
#         },
#         {
#             "description": "Manufactures commercial refrigeration systems for supermarkets, restaurants, and food processing facilities",
#             "core_offerings": ["Commercial refrigeration", "Industrial cooling systems"],
#             "industry": "Industrial Equipment Manufacturing",
#             "target_markets": "Retailers and food manufacturers",
#             "business_model": ["Manufacturer", "B2B"],
#             "expected_relevance": "none",
#         },
#         {
#             "description": "Provides specialized transportation and temperature-controlled storage for pharmaceutical products",
#             "core_offerings": ["Cold chain logistics", "Pharmaceutical transportation", "Temperature-controlled warehousing"],
#             "industry": "Logistics",
#             "target_markets": "Pharmaceutical companies and hospitals",
#             "business_model": ["Service Provider", "B2B"],
#             "expected_relevance": "high",
#         },
#     ]

#     query_embedding = generate_query_embedding(query)

#     # Exclude evaluation metadata from embedding generation.
#     company_data = [
#         {
#             key: value
#             for key, value in company.items()
#             if key != "expected_relevance"
#         }
#         for company in companies
#     ]

#     company_embeddings = generate_company_embeddings(company_data)

#     similarities = calculate_cosine_similarity(
#         query_embedding,
#         company_embeddings,
#     )

#     print("\nQuery embedding shape:", query_embedding.shape)
#     print("Company embeddings shape:", company_embeddings.shape)
#     print("Similarity scores:", similarities)

#     assert query_embedding.shape == (384,)
#     assert company_embeddings.shape == (20, 384)
#     assert similarities.shape == (20,)

#     assert np.all(np.isfinite(similarities))
#     assert np.all(similarities >= -1.0)
#     assert np.all(similarities <= 1.0)

#     ranked_indices = np.argsort(similarities)[::-1]

#     print("\nRanked companies:")

#     for rank, index in enumerate(ranked_indices, start=1):
#         company = companies[index]

#         print(
#             f"{rank:2}. Score: {similarities[index]:.4f} | "
#             f"Expected: {company['expected_relevance']:4} | "
#             f"Industry: {company['industry']} | "
#             f"Description: {company['description']}"
#         )






import numpy as np
from sentence_transformers import util

from src.search.semantic_search import get_embedding_model




def test_similarity_by_semantic_field():
    model = get_embedding_model()

    query = SemanticQuery(
        description="Companies providing logistics services",
        core_offerings="Freight transportation, warehousing",
        industry="Logistics",
        target_markets="Businesses in Germany",
        business_model=["Service Provider", "B2B"],
    )

    companies = [
        {
            "description": "Provides freight transportation and supply chain management services across Europe",
            "core_offerings": ["Freight transportation", "Supply chain management", "Warehousing"],
            "industry": "Logistics",
            "target_markets": "Businesses",
            "business_model": ["Service Provider", "B2B"],
            "expected_relevance": "high",
        },
        {
            "description": "Develops cloud-based accounting software for small and medium-sized businesses",
            "core_offerings": ["Accounting software", "Financial reporting", "Invoicing"],
            "industry": "Software Development",
            "target_markets": "Small and medium-sized businesses",
            "business_model": ["SaaS", "B2B"],
            "expected_relevance": "none",
        },
        {
            "description": "Operates a network of warehouses and distribution centers for e-commerce companies",
            "core_offerings": ["Warehousing", "Order fulfillment", "Inventory management"],
            "industry": "Logistics",
            "target_markets": "E-commerce businesses",
            "business_model": ["Service Provider", "B2B"],
            "expected_relevance": "high",
        },
        {
            "description": "Manufactures electric vehicle batteries for automotive companies",
            "core_offerings": ["Lithium-ion batteries", "Battery systems", "Energy storage"],
            "industry": "Battery Manufacturing",
            "target_markets": "Automotive manufacturers",
            "business_model": ["Manufacturer", "B2B"],
            "expected_relevance": "none",
        },
        {
            "description": "Develops transportation management software that helps logistics companies optimize delivery routes and fleet operations",
            "core_offerings": ["Transportation management software", "Route optimization", "Fleet management"],
            "industry": "Software Development",
            "target_markets": "Logistics companies",
            "business_model": ["SaaS", "B2B"],
            "expected_relevance": "low",
        },
        {
            "description": "Provides international freight forwarding, customs clearance, and cross-border transportation services",
            "core_offerings": ["Freight forwarding", "Customs clearance", "International shipping"],
            "industry": "Logistics",
            "target_markets": "Importers and exporters",
            "business_model": ["Service Provider", "B2B"],
            "expected_relevance": "high",
        },
        {
            "description": "Manufactures industrial conveyor systems and automated sorting equipment for distribution centers",
            "core_offerings": ["Conveyor systems", "Sorting equipment", "Warehouse automation"],
            "industry": "Industrial Machinery Manufacturing",
            "target_markets": "Warehouses and manufacturing companies",
            "business_model": ["Manufacturer", "B2B"],
            "expected_relevance": "low",
        },
        {
            "description": "Operates an online marketplace connecting consumers with local restaurants and food delivery couriers",
            "core_offerings": ["Food delivery", "Online marketplace", "Courier coordination"],
            "industry": "Food Delivery",
            "target_markets": "Consumers and restaurants",
            "business_model": ["Marketplace", "B2C", "B2B"],
            "expected_relevance": "low",
        },
        {
            "description": "Provides last-mile delivery services for retailers and e-commerce businesses throughout Germany",
            "core_offerings": ["Last-mile delivery", "Parcel delivery", "Courier services"],
            "industry": "Logistics",
            "target_markets": "Retailers and e-commerce businesses",
            "business_model": ["Service Provider", "B2B"],
            "expected_relevance": "high",
        },
        {
            "description": "Develops enterprise resource planning software with modules for inventory, procurement, and supply chain management",
            "core_offerings": ["ERP software", "Inventory management", "Procurement software"],
            "industry": "Enterprise Software",
            "target_markets": "Medium and large enterprises",
            "business_model": ["SaaS", "B2B"],
            "expected_relevance": "low",
        },
        {
            "description": "Provides passenger transportation services through a fleet of buses operating across Germany",
            "core_offerings": ["Passenger transportation", "Bus services", "Intercity transport"],
            "industry": "Transportation",
            "target_markets": "Individual passengers",
            "business_model": ["Service Provider", "B2C"],
            "expected_relevance": "none",
        },
        {
            "description": "Manufactures packaging materials and cardboard boxes for shipping and e-commerce operations",
            "core_offerings": ["Packaging materials", "Cardboard boxes", "Protective packaging"],
            "industry": "Packaging Manufacturing",
            "target_markets": "Manufacturers and retailers",
            "business_model": ["Manufacturer", "B2B"],
            "expected_relevance": "none",
        },
        {
            "description": "Provides contract logistics services including warehousing, inventory management, and distribution for industrial clients",
            "core_offerings": ["Contract logistics", "Warehousing", "Distribution"],
            "industry": "Logistics",
            "target_markets": "Industrial companies",
            "business_model": ["Service Provider", "B2B"],
            "expected_relevance": "high",
        },
        {
            "description": "Develops artificial intelligence solutions for predicting product demand and optimizing warehouse inventory levels",
            "core_offerings": ["Demand forecasting", "Inventory optimization", "Predictive analytics"],
            "industry": "Artificial Intelligence Software",
            "target_markets": "Retailers and logistics companies",
            "business_model": ["SaaS", "B2B"],
            "expected_relevance": "low",
        },
        {
            "description": "Operates a fleet of trucks providing domestic and international road freight transportation",
            "core_offerings": ["Road freight", "Full truckload transportation", "Partial truckload transportation"],
            "industry": "Road Transportation",
            "target_markets": "Manufacturers and distributors",
            "business_model": ["Service Provider", "B2B"],
            "expected_relevance": "high",
        },
        {
            "description": "Provides residential and commercial cleaning services in major German cities",
            "core_offerings": ["Office cleaning", "Residential cleaning", "Facility maintenance"],
            "industry": "Cleaning Services",
            "target_markets": "Businesses and households",
            "business_model": ["Service Provider", "B2C", "B2B"],
            "expected_relevance": "none",
        },
        {
            "description": "Develops warehouse management systems that help distribution centers track inventory and coordinate shipments",
            "core_offerings": ["Warehouse management software", "Inventory tracking", "Shipment coordination"],
            "industry": "Software Development",
            "target_markets": "Warehouses and distribution centers",
            "business_model": ["SaaS", "B2B"],
            "expected_relevance": "low",
        },
        {
            "description": "Provides maritime shipping services and operates container vessels for international cargo transportation",
            "core_offerings": ["Container shipping", "Maritime freight", "International cargo transport"],
            "industry": "Maritime Transportation",
            "target_markets": "Importers and exporters",
            "business_model": ["Service Provider", "B2B"],
            "expected_relevance": "high",
        },
        {
            "description": "Manufactures commercial refrigeration systems for supermarkets, restaurants, and food processing facilities",
            "core_offerings": ["Commercial refrigeration", "Industrial cooling systems"],
            "industry": "Industrial Equipment Manufacturing",
            "target_markets": "Retailers and food manufacturers",
            "business_model": ["Manufacturer", "B2B"],
            "expected_relevance": "none",
        },
        {
            "description": "Provides specialized transportation and temperature-controlled storage for pharmaceutical products",
            "core_offerings": ["Cold chain logistics", "Pharmaceutical transportation", "Temperature-controlled warehousing"],
            "industry": "Logistics",
            "target_markets": "Pharmaceutical companies and hospitals",
            "business_model": ["Service Provider", "B2B"],
            "expected_relevance": "high",
        },
    ]

    fields = [
        "description",
        "core_offerings",
        "industry",
        "target_markets",
        "business_model",
    ]

    def normalize_value(value):
        if isinstance(value, list):
            return ", ".join(str(item) for item in value)

        return str(value) if value is not None else ""

    def encode_texts(texts, prefix):
        prefixed_texts = [
            f"{prefix}: {text}" for text in texts
        ]

        return model.encode(
            prefixed_texts,
            convert_to_tensor=True,
            normalize_embeddings=True,
        )

    results = {}

    # Comparăm fiecare câmp semantic separat.
    for field in fields:
        query_text = normalize_value(
            getattr(query, field)
        )

        company_texts = [
            normalize_value(company.get(field))
            for company in companies
        ]

        query_embedding = encode_texts(
            [query_text],
            "query",
        )

        company_embeddings = encode_texts(
            company_texts,
            "passage",
        )

        similarities = util.cos_sim(
            query_embedding,
            company_embeddings,
        )[0].cpu().numpy()

        results[field] = similarities

    # Comparăm și scorurile obținute prin embeddingurile combinate.
    query_embedding = generate_query_embedding(query)

    company_embeddings = generate_company_embeddings(
        companies
    )

    combined_scores = calculate_cosine_similarity(
        query_embedding,
        company_embeddings,
    )

    results["combined"] = combined_scores

    # Afișăm rezultatele pentru fiecare câmp.
    for field, scores in results.items():
        print("\n" + "=" * 80)
        print(f"FIELD: {field.upper()}")
        print("=" * 80)

        ranked_indices = np.argsort(scores)[::-1]

        for rank, index in enumerate(
            ranked_indices,
            start=1,
        ):
            company = companies[index]

            print(
                f"{rank:2}. Score: {scores[index]:.4f} | "
                f"Industry: {company.get('industry')} | "
                f"Description: {company.get('description')}"
            )

    # Verificări.
    assert len(results) == 6

    for scores in results.values():
        assert scores.shape == (len(companies),)
        assert np.all(np.isfinite(scores))
        assert np.all(scores >= -1.0)
        assert np.all(scores <= 1.0)
