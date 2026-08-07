from rest_framework.decorators import api_view
from rest_framework.response import Response
from recommender import engine

@api_view(['GET'])
def get_product_list(request):
    return Response({'product_ids': engine.get_product_ids()})

@api_view(['GET'])
def recommend_products(request):
    product_id = request.GET.get('product_id')
    model_choice = request.GET.get('model_choice', 'KMeans')
    top_n = int(request.GET.get('top_n', 10))

    if not product_id:
        return Response({'error': 'product_id parameter is required'}, status=400)

    recommendations, cluster_id = engine.recommend(product_id, model_choice, top_n)

    return Response({
        'selected_product_id': product_id,
        'model_choice': model_choice,
        'cluster_id': cluster_id,
        'recommendations': recommendations
    })