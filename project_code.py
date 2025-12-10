import pandas as pd
import numpy as np

# Caminhos dos arquivos gerados na etapa de processamento
FEATURE_MATRIX_PATH = '/home/ubuntu/feature_matrix.csv'
PROJECT_INFO_PATH = '/home/ubuntu/project_info.csv'

def cosine_similarity_manual(vec1, vec2):
    """Calcula a similaridade de cosseno entre dois vetores numpy."""
    dot_product = np.dot(vec1, vec2)
    norm_a = np.linalg.norm(vec1)
    norm_b = np.linalg.norm(vec2)
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot_product / (norm_a * norm_b)

def get_recommendations_manual(project_id, feature_df, project_info_df, top_n=5):
    """
    Calcula a similaridade de cosseno entre o projeto de entrada e todos os outros
    e retorna os N projetos mais similares (recomendações) usando numpy.
    """
    try:
        # Vetor do projeto de entrada
        input_vector = feature_df.loc[project_id].values
    except KeyError:
        return f"Erro: Projeto com ID {project_id} não encontrado na matriz de features."

    sim_scores = []
    
    # Iterar sobre todos os projetos para calcular a similaridade
    for current_id, row in feature_df.iterrows():
        if current_id == project_id:
            continue # Ignorar o próprio projeto
            
        current_vector = row.values
        
        # Calcular a similaridade de cosseno
        similarity = cosine_similarity_manual(input_vector, current_vector)
        
        sim_scores.append((current_id, similarity))
    
    # Ordenar os projetos com base nas pontuações de similaridade
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
    
    # Obter os N projetos mais similares
    top_scores = sim_scores[:top_n]
    
    # Obter os IDs dos projetos recomendados
    recommended_project_ids = [score[0] for score in top_scores]
    
    # Obter as informações detalhadas dos projetos recomendados
    recommendations = project_info_df[project_info_df['ID_PROJETO'].isin(recommended_project_ids)].copy()
    
    # Adicionar a pontuação de similaridade
    sim_scores_dict = {score[0]: score[1] for score in top_scores}
    recommendations['SIMILARIDADE'] = recommendations['ID_PROJETO'].map(sim_scores_dict)
    
    # Ordenar pelo score de similaridade
    recommendations = recommendations.sort_values(by='SIMILARIDADE', ascending=False)
    
    return recommendations

if __name__ == '__main__':
    # Carregar os dados
    feature_df = pd.read_csv(FEATURE_MATRIX_PATH, index_col=0)
    project_info_df = pd.read_csv(PROJECT_INFO_PATH)
    
    # Escolher um projeto de exemplo para recomendação (o primeiro da lista)
    sample_project_id = feature_df.index[0] # ID 2330
    
    print(f"--- Projeto de Entrada: ID {sample_project_id} ---")
    
    # Obter informações do projeto de entrada
    input_project_info = project_info_df[project_info_df['ID_PROJETO'] == sample_project_id]
    print(input_project_info[['PROJETO / SOLICITAÇÃO', 'CIDADE', 'ESTADO', 'SEGUIMENTO']].to_markdown(index=False))
    
    # Gerar as 5 principais recomendações
    top_n = 5
    recommendations = get_recommendations_manual(sample_project_id, feature_df, project_info_df, top_n)
    
    print(f"\n--- Top {top_n} Recomendações de Projetos Similares ---")
    print(recommendations[['ID_PROJETO', 'PROJETO / SOLICITAÇÃO', 'CIDADE', 'ESTADO', 'SIMILARIDADE']].to_markdown(index=False))
    
    # Salvar o resultado da recomendação para inclusão no relatório
    recommendations.to_csv('/home/ubuntu/sample_recommendations.csv', index=False)
    
    # Salvar o código para o usuário
    with open('/home/ubuntu/recommendation_system_v2.py', 'r') as f:
        code_content = f.read()
    with open('/home/ubuntu/project_code.py', 'w') as f:
        f.write(code_content)
    
    print("\nCódigo do sistema de recomendação salvo em /home/ubuntu/project_code.py")
    print("Resultados de exemplo salvos em /home/ubuntu/sample_recommendations.csv")
