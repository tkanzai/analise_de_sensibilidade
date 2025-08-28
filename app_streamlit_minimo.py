import streamlit as st
import numpy as np
import pandas as pd
import re
from typing import Dict, List
import sys
import os
import math

# Configuração da página
st.set_page_config(
    page_title="Análise de Sensibilidade",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Classe de análise (sem matplotlib)
class AnaliseSensibilidadeSimples:
    """Classe para análise de sensibilidade de expressões algébricas."""
    
    def __init__(self):
        self.expressao = None
        self.variaveis = {}
        self.valor_base = None
    
    def definir_expressao(self, expressao: str, variaveis: Dict[str, float]) -> None:
        """Define a expressão e variáveis."""
        self.expressao = expressao
        self.variaveis = variaveis.copy()
        self.valor_base = self._avaliar_expressao(variaveis)
        
    def definir_expressao_alfabeto(self, expressao: str, valores: List[float]) -> None:
        """Define expressão com variáveis alfabéticas."""
        variaveis_encontradas = sorted(set(re.findall(r'[A-Z]', expressao)))
        if len(variaveis_encontradas) != len(valores):
            raise ValueError(f"Número de variáveis ({len(variaveis_encontradas)}) não corresponde ao número de valores ({len(valores)})")
        
        variaveis_dict = {var: val for var, val in zip(variaveis_encontradas, valores)}
        self.definir_expressao(expressao, variaveis_dict)
    
    def executar_analise(self, variacao_percentual: float = 20, num_pontos: int = 50) -> Dict:
        """Executa a análise de sensibilidade."""
        resultados = {}
        
        for nome_var, valor_original in self.variaveis.items():
            delta = valor_original * (variacao_percentual / 100)
            valor_min = valor_original - delta
            valor_max = valor_original + delta
            
            valores_var = np.linspace(valor_min, valor_max, num_pontos)
            resultados_var = []
            
            for valor in valores_var:
                vars_temp = self.variaveis.copy()
                vars_temp[nome_var] = valor
                try:
                    resultado = self._avaliar_expressao(vars_temp)
                    resultados_var.append(resultado)
                except:
                    resultados_var.append(np.nan)
            
            resultados[nome_var] = {
                'valores': valores_var,
                'resultados': np.array(resultados_var),
                'valor_original': valor_original
            }
        
        # Calcular métricas
        metricas = self._calcular_metricas(resultados)
        
        return {
            'expressao': self.expressao,
            'variaveis': self.variaveis.copy(),
            'valor_base': self.valor_base,
            'variacao_percentual': variacao_percentual,
            'resultados': resultados,
            'metricas': metricas
        }
    
    def obter_ranking_sensibilidade(self, variacao_percentual: float = 10) -> List[tuple]:
        """Calcula ranking de sensibilidade."""
        sensibilidades = []
        
        for nome_var, valor_original in self.variaveis.items():
            delta = valor_original * (variacao_percentual / 100)
            
            vars_pos = self.variaveis.copy()
            vars_neg = self.variaveis.copy()
            vars_pos[nome_var] = valor_original + delta
            vars_neg[nome_var] = valor_original - delta
            
            try:
                resultado_pos = self._avaliar_expressao(vars_pos)
                resultado_neg = self._avaliar_expressao(vars_neg)
                
                sensibilidade = max(
                    abs(resultado_pos - self.valor_base),
                    abs(resultado_neg - self.valor_base)
                )
            except:
                sensibilidade = 0
            
            sensibilidades.append((nome_var, sensibilidade))
        
        return sorted(sensibilidades, key=lambda x: x[1], reverse=True)
    
    def _avaliar_expressao(self, valores: Dict[str, float]) -> float:
        """Avalia a expressão com os valores fornecidos."""
        expressao_processada = self.expressao
        
        # Substituir funções matemáticas
        substituicoes = [
            ('sqrt', 'math.sqrt'),
            ('sin', 'math.sin'),
            ('cos', 'math.cos'),
            ('tan', 'math.tan'),
            ('log', 'math.log'),
            ('exp', 'math.exp'),
            ('pi', 'math.pi'),
            ('e', 'math.e')
        ]
        
        for padrao, substituto in substituicoes:
            expressao_processada = expressao_processada.replace(padrao, substituto)
        
        # Criar contexto seguro
        contexto_seguro = {
            'math': math,
            '__builtins__': {}
        }
        contexto_seguro.update(valores)
        
        resultado = eval(expressao_processada, contexto_seguro)
        return float(resultado)
    
    def _calcular_metricas(self, resultados: Dict) -> Dict:
        """Calcula métricas de sensibilidade."""
        metricas = {}
        
        for nome_var, dados in resultados.items():
            resultados_validos = dados['resultados'][~np.isnan(dados['resultados'])]
            
            if len(resultados_validos) > 0:
                sens_max = np.max(np.abs(resultados_validos - self.valor_base))
                
                if self.valor_base != 0:
                    impacto_rel = (sens_max / abs(self.valor_base)) * 100
                else:
                    impacto_rel = float('inf')
                
                cv = np.std(resultados_validos) / np.mean(resultados_validos) if np.mean(resultados_validos) != 0 else float('inf')
                
                metricas[nome_var] = {
                    'sensibilidade_maxima': sens_max,
                    'impacto_relativo': impacto_rel,
                    'coeficiente_variacao': cv,
                    'amplitude': np.max(resultados_validos) - np.min(resultados_validos)
                }
            else:
                metricas[nome_var] = {
                    'sensibilidade_maxima': np.nan,
                    'impacto_relativo': np.nan,
                    'coeficiente_variacao': np.nan,
                    'amplitude': np.nan
                }
        
        return metricas

def main():
    # Cabeçalho principal
    st.title("🔬 Análise de Sensibilidade de Expressões Algébricas")
    st.markdown("### Ferramenta Interativa de Análise")
    
    # Sidebar com configurações
    with st.sidebar:
        st.header("⚙️ Configurações")
        
        # Método de entrada
        metodo_entrada = st.selectbox(
            "Método de Entrada:",
            ["Nomes Genéricos", "Variáveis Alfabéticas"],
            help="Escolha como definir as variáveis da expressão"
        )
        
        st.divider()
        
        # Parâmetros da análise
        st.subheader("📊 Parâmetros da Análise")
        
        variacao_percentual = st.slider(
            "Variação Percentual (%)",
            min_value=1,
            max_value=100,
            value=20,
            help="Percentual de variação aplicado para cima e para baixo do valor original de cada variável (ex: 20% = de -20% a +20%)"
        )
        
        num_pontos = st.slider(
            "Número de Pontos",
            min_value=10,
            max_value=200,
            value=50,
            help="Quantidade de pontos para análise (mais pontos = maior precisão)"
        )
        
        st.divider()

    # Área principal
    if metodo_entrada == "Nomes Genéricos":
        mostrar_interface_generica(variacao_percentual, num_pontos)
    else:
        mostrar_interface_alfabetica(variacao_percentual, num_pontos)

def detectar_variaveis(expressao: str) -> List[str]:
    """Detecta variáveis em uma expressão."""
    funcoes = {'sqrt', 'sin', 'cos', 'tan', 'log', 'exp', 'abs', 'pi', 'e', 'math'}
    identificadores = re.findall(r'[a-zA-Z_][a-zA-Z0-9_]*', expressao)
    variaveis = [id for id in set(identificadores) if id not in funcoes]
    return sorted(variaveis)

def detectar_variaveis_alfabeticas(expressao: str) -> List[str]:
    """Detecta variáveis alfabéticas (A, B, C, etc.)."""
    variaveis = sorted(set(re.findall(r'[A-Z]', expressao)))
    return variaveis

def mostrar_interface_generica(variacao_percentual: int, num_pontos: int):
    """Interface para entrada com nomes genéricos de variáveis."""
    
    st.header("📝 Definir Expressão com Nomes Genéricos")
    
    # Layout em coluna única para maximizar espaço dos gráficos
    st.subheader("Expressão Matemática")
    
    expressao = st.text_area(
        "Digite sua expressão matemática:",
        placeholder="Ex: velocidade * tempo + 0.5 * aceleracao * tempo**2",
        help="Use operadores: +, -, *, /, **, sqrt(), sin(), cos(), log(), exp()",
        height=120,
        key="expr_generica"
    )
    
    with st.expander("ℹ️ Operadores e Funções Suportadas"):
        st.markdown("""
        **Operadores Básicos:**
        - `+` (adição), `-` (subtração), `*` (multiplicação), `/` (divisão)
        - `**` (potenciação)
        
        **Funções Matemáticas:**
        - `sqrt(x)` - raiz quadrada
        - `sin(x)`, `cos(x)`, `tan(x)` - funções trigonométricas
        - `log(x)` - logaritmo natural
        - `exp(x)` - exponencial
        - `abs(x)` - valor absoluto
        
        **Constantes:**
        - `pi` - π (3.14159...)
        - `e` - número de Euler (2.71828...)
        """)
    
    st.subheader("Variáveis")
    
    if expressao:
        variaveis_detectadas = detectar_variaveis(expressao)
        if variaveis_detectadas:
            st.success(f"Variáveis detectadas: {', '.join(variaveis_detectadas)}")
            
            # Organizar campos de variáveis em colunas para economizar espaço vertical
            num_vars = len(variaveis_detectadas)
            if num_vars <= 4:
                cols = st.columns(num_vars)
            else:
                cols = st.columns(4)  # Máximo 4 colunas
            
            variaveis_valores = {}
            for i, var in enumerate(variaveis_detectadas):
                col_idx = i % len(cols)
                with cols[col_idx]:
                    valor = st.number_input(
                        f"Valor de '{var}':",
                        value=1.0,
                        format="%.6f",
                        key=f"var_{var}_gen"
                    )
                    variaveis_valores[var] = valor
            
            if st.button("🔍 Executar Análise", type="primary", key="analisar_gen"):
                executar_analise_generica(expressao, variaveis_valores, variacao_percentual, num_pontos)
        else:
            st.warning("Nenhuma variável detectada na expressão")
    else:
        st.info("Digite uma expressão para detectar as variáveis automaticamente")

def mostrar_interface_alfabetica(variacao_percentual: int, num_pontos: int):
    """Interface para entrada com variáveis alfabéticas."""
    
    st.header("🔤 Definir Expressão com Variáveis Alfabéticas")
    
    # Layout em coluna única para maximizar espaço dos gráficos
    st.subheader("Expressão Matemática")
    
    expressao_alfa = st.text_area(
        "Digite sua expressão usando A, B, C, etc.:",
        placeholder="Ex: A**2 + B*C - D/2",
        help="Use variáveis A, B, C, D, etc. para representar os parâmetros",
        height=120,
        key="expr_alfa"
    )
    
    if st.button("📋 Usar Expressão do Notebook Original", key="expr_original"):
        executar_exemplo_original(variacao_percentual, num_pontos)
    
    st.subheader("Valores das Variáveis")
    
    if expressao_alfa:
        variaveis_alfa = detectar_variaveis_alfabeticas(expressao_alfa)
        if variaveis_alfa:
            st.success(f"Variáveis: {', '.join(variaveis_alfa)}")
            
            # Organizar campos de variáveis em colunas para economizar espaço vertical
            num_vars = len(variaveis_alfa)
            if num_vars <= 4:
                cols = st.columns(num_vars)
            else:
                cols = st.columns(4)  # Máximo 4 colunas
            
            valores_alfa = []
            for i, var in enumerate(variaveis_alfa):
                col_idx = i % len(cols)
                with cols[col_idx]:
                    valor = st.number_input(
                        f"Valor de '{var}':",
                        value=1.0,
                        format="%.6f",
                        key=f"alfa_{var}_{i}"
                    )
                    valores_alfa.append(valor)
            
            if st.button("🔍 Executar Análise Alfabética", type="primary", key="analisar_alfa"):
                executar_analise_alfabetica(expressao_alfa, valores_alfa, variacao_percentual, num_pontos)

def executar_analise_generica(expressao: str, variaveis: Dict[str, float], 
                            variacao_percentual: int, num_pontos: int):
    """Executa análise com nomes genéricos."""
    
    try:
        with st.spinner('🔄 Executando análise de sensibilidade...'):
            analisador = AnaliseSensibilidadeSimples()
            analisador.definir_expressao(expressao, variaveis)
            
            resultados = analisador.executar_analise(
                variacao_percentual=variacao_percentual,
                num_pontos=num_pontos
            )
            
            mostrar_resultados(analisador, resultados, variacao_percentual)
            
    except Exception as e:
        st.error(f"❌ Erro na análise: {str(e)}")
        st.info("Verifique se a expressão está correta e todas as variáveis foram definidas.")

def executar_analise_alfabetica(expressao: str, valores: List[float], 
                              variacao_percentual: int, num_pontos: int):
    """Executa análise com variáveis alfabéticas."""
    
    try:
        with st.spinner('🔄 Executando análise de sensibilidade...'):
            analisador = AnaliseSensibilidadeSimples()
            analisador.definir_expressao_alfabeto(expressao, valores)
            
            resultados = analisador.executar_analise(
                variacao_percentual=variacao_percentual,
                num_pontos=num_pontos
            )
            
            mostrar_resultados(analisador, resultados, variacao_percentual)
            
    except Exception as e:
        st.error(f"❌ Erro na análise: {str(e)}")
        st.info("Verifique se a expressão está correta e o número de valores corresponde às variáveis.")

def mostrar_resultados(analisador: AnaliseSensibilidadeSimples, resultados: Dict, variacao_percentual: int):
    """Mostra os resultados da análise."""
    
    st.success("✅ Análise concluída com sucesso!")
    
    # Informações básicas em layout expandido
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("🎯 Valor Base", f"{analisador.valor_base:.6f}")
    
    with col2:
        st.metric("📊 Variação", f"±{variacao_percentual}%")
    
    with col3:
        st.metric("🔢 Variáveis", len(analisador.variaveis))
    
    with col4:
        # Mostrar a variável mais sensível
        ranking = analisador.obter_ranking_sensibilidade(variacao_percentual=variacao_percentual)
        if ranking:
            st.metric("🏆 Mais Sensível", ranking[0][0])
    
    # Layout em largura total para melhor visualização
    
    # Ranking de sensibilidade em largura total
    st.subheader("🏆 Ranking de Sensibilidade")
    
    df_ranking = pd.DataFrame(ranking, columns=['Variável', 'Sensibilidade'])
    df_ranking['Posição'] = range(1, len(df_ranking) + 1)
    df_ranking = df_ranking[['Posição', 'Variável', 'Sensibilidade']]
    
    st.dataframe(df_ranking, use_container_width=True, height=300)
    
    # Impacto das variáveis em largura total
    st.subheader("🔥 Impacto das Variáveis")
    
    criar_mapa_calor_percentual(analisador, resultados, variacao_percentual)
    
    # Métricas detalhadas em largura total
    st.subheader("📈 Métricas Detalhadas")
    
    metricas = resultados['metricas']
    
    dados_metricas = []
    for var, metrica in metricas.items():
        dados_metricas.append({
            'Variável': var,
            'Sensibilidade Máxima': f"{metrica['sensibilidade_maxima']:.6f}",
            'Impacto Relativo (%)': f"{metrica['impacto_relativo']:.2f}",
            'Coef. Variação': f"{metrica['coeficiente_variacao']:.4f}",
            'Amplitude': f"{metrica['amplitude']:.6f}"
        })
    
    df_metricas = pd.DataFrame(dados_metricas)
    st.dataframe(df_metricas, use_container_width=True, height=200)
    
    # Gráficos em largura total
    st.subheader("📊 Gráficos de Sensibilidade")
    
    # Organizar gráficos ocupando toda a largura
    num_variaveis = len(resultados['resultados'])
    
    if num_variaveis == 1:
        # Para 1 variável, usar largura total
        nome_var, dados = next(iter(resultados['resultados'].items()))
        criar_grafico_individual_expandido(nome_var, dados, analisador.valor_base)
    elif num_variaveis == 2:
        # Para 2 variáveis, usar colunas equilibradas
        cols = st.columns(2)
        for i, (nome_var, dados) in enumerate(resultados['resultados'].items()):
            with cols[i]:
                criar_grafico_individual_expandido(nome_var, dados, analisador.valor_base)
    else:
        # Para 3+ variáveis, usar tabs em largura total
        tabs = st.tabs([f"📈 {var}" for var in resultados['resultados'].keys()])
        
        for i, (nome_var, dados) in enumerate(resultados['resultados'].items()):
            with tabs[i]:
                criar_grafico_individual_expandido(nome_var, dados, analisador.valor_base)
    
    # Downloads em layout expandido
    st.markdown("---")
    st.subheader("💾 Exportar Resultados")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        relatorio = gerar_relatorio_texto(analisador, resultados)
        st.download_button(
            label="📄 Download Relatório (TXT)",
            data=relatorio,
            file_name="analise_sensibilidade.txt",
            mime="text/plain"
        )
    
    with col2:
        dados_csv = gerar_dados_csv(resultados)
        st.download_button(
            label="📊 Download Dados (CSV)",
            data=dados_csv,
            file_name="dados_sensibilidade.csv",
            mime="text/csv"
        )
    
    with col3:
        # Botão para download do resumo de impactos
        resumo_impactos = gerar_resumo_impactos(analisador, resultados)
        st.download_button(
            label="🔥 Download Mapa de Impactos (TXT)",
            data=resumo_impactos,
            file_name="mapa_impactos.txt",
            mime="text/plain"
        )

def criar_mapa_calor_percentual(analisador: AnaliseSensibilidadeSimples, resultados: Dict, variacao_percentual: int):
    """Cria mapa de calor mostrando percentual de impacto de cada variável."""
    
    # Calcular impactos percentuais
    impactos_data = []
    
    for var, metrica in resultados['metricas'].items():
        impacto_rel = metrica['impacto_relativo']
        if not np.isnan(impacto_rel) and not np.isinf(impacto_rel):
            impactos_data.append({
                'Variável': var,
                'Impacto (%)': impacto_rel
            })
    
    if impactos_data:
        df_impactos = pd.DataFrame(impactos_data)
        
        # Criar gráfico de barras como mapa de calor
        df_impactos_sorted = df_impactos.sort_values('Impacto (%)', ascending=True)
        
        # Usar gráfico de barras horizontal em largura total
        st.bar_chart(
            df_impactos_sorted.set_index('Variável')['Impacto (%)'],
            height=400,
            use_container_width=True
        )
        
        # Mostrar tabela com cores em largura total
        st.dataframe(
            df_impactos_sorted.style.background_gradient(subset=['Impacto (%)']),
            use_container_width=True
        )
    else:
        st.warning("Não foi possível calcular impactos percentuais")

def criar_grafico_individual_expandido(nome_var: str, dados: Dict, valor_base: float):
    """Cria gráfico individual expandido para uma variável."""
    
    # Filtrar valores válidos
    mask_valido = ~np.isnan(dados['resultados'])
    valores_validos = dados['valores'][mask_valido]
    resultados_validos = dados['resultados'][mask_valido]
    
    if len(valores_validos) > 0:
        # Criar DataFrame para o gráfico
        df_grafico = pd.DataFrame({
            nome_var: valores_validos,
            'Resultado': resultados_validos
        })
        
        # Gráfico de linha em largura total
        st.line_chart(df_grafico.set_index(nome_var), height=500, use_container_width=True)
        
        # Informações adicionais em colunas
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric(
                f"Valor Original",
                f"{dados['valor_original']:.4f}"
            )
        
        with col2:
            st.metric(
                f"Resultado Base",
                f"{valor_base:.4f}"
            )
        
        with col3:
            # Calcular variação máxima
            var_max = np.max(np.abs(resultados_validos - valor_base))
            st.metric(
                f"Variação Máxima",
                f"{var_max:.4f}"
            )
        
        # Estatísticas da variável
        st.markdown(f"""
        **Estatísticas para {nome_var}:**
        - Resultado mínimo: {np.min(resultados_validos):.6f}
        - Resultado máximo: {np.max(resultados_validos):.6f}
        - Amplitude: {np.max(resultados_validos) - np.min(resultados_validos):.6f}
        - Desvio padrão: {np.std(resultados_validos):.6f}
        """)

def gerar_resumo_impactos(analisador: AnaliseSensibilidadeSimples, resultados: Dict) -> str:
    """Gera resumo dos impactos percentuais para download."""
    
    resumo = "=" * 60 + "\n"
    resumo += "           MAPA DE IMPACTOS - ANÁLISE DE SENSIBILIDADE\n"
    resumo += "=" * 60 + "\n\n"
    
    resumo += f"Expressão: {analisador.expressao}\n"
    resumo += f"Valor base: {analisador.valor_base:.6f}\n"
    resumo += f"Variação aplicada: ±{resultados['variacao_percentual']}%\n\n"
    
    resumo += "RANKING DE IMPACTO (%):\n"
    resumo += "-" * 40 + "\n"
    
    # Ordenar por impacto
    impactos_ordenados = []
    for var, metrica in resultados['metricas'].items():
        impacto = metrica['impacto_relativo']
        if not np.isnan(impacto) and not np.isinf(impacto):
            impactos_ordenados.append((var, impacto))
    
    impactos_ordenados.sort(key=lambda x: x[1], reverse=True)
    
    for i, (var, impacto) in enumerate(impactos_ordenados, 1):
        resumo += f"{i:2d}. {var:15s}: {impacto:8.2f}%\n"
    
    resumo += "\nDETALHES POR VARIÁVEL:\n"
    resumo += "-" * 40 + "\n"
    
    for var, metrica in resultados['metricas'].items():
        resumo += f"\n{var}:\n"
        resumo += f"  • Impacto relativo: {metrica['impacto_relativo']:.2f}%\n"
        resumo += f"  • Sensibilidade máxima: {metrica['sensibilidade_maxima']:.6f}\n"
        resumo += f"  • Amplitude de variação: {metrica['amplitude']:.6f}\n"
        resumo += f"  • Coeficiente de variação: {metrica['coeficiente_variacao']:.4f}\n"
    
    resumo += "\n" + "=" * 60 + "\n"
    resumo += "Legenda:\n"
    resumo += "• Impacto relativo: Percentual de mudança no resultado final\n"
    resumo += "• Sensibilidade máxima: Maior variação absoluta observada\n"
    resumo += "• Amplitude: Diferença entre máximo e mínimo\n"
    resumo += "• Coef. variação: Medida de variabilidade relativa\n"
    
    return resumo

def gerar_relatorio_texto(analisador: AnaliseSensibilidadeSimples, resultados: Dict) -> str:
    """Gera relatório em formato texto."""
    
    relatorio = "=" * 60 + "\n"
    relatorio += "           RELATÓRIO DE ANÁLISE DE SENSIBILIDADE\n"
    relatorio += "=" * 60 + "\n\n"
    
    relatorio += f"Expressão: {analisador.expressao}\n"
    relatorio += f"Valor base: {analisador.valor_base:.6f}\n\n"
    
    relatorio += "VARIÁVEIS E VALORES:\n"
    relatorio += "-" * 30 + "\n"
    for var, val in analisador.variaveis.items():
        relatorio += f"{var}: {val}\n"
    
    relatorio += f"\nPARÂMETROS DA ANÁLISE:\n"
    relatorio += "-" * 30 + "\n"
    relatorio += f"Variação percentual: ±{resultados['variacao_percentual']}%\n"
    
    relatorio += f"\nMÉTRICAS DE SENSIBILIDADE:\n"
    relatorio += "-" * 30 + "\n"
    for var, metricas in resultados['metricas'].items():
        relatorio += f"\n{var}:\n"
        relatorio += f"  Sensibilidade máxima: {metricas['sensibilidade_maxima']:.6f}\n"
        relatorio += f"  Impacto relativo: {metricas['impacto_relativo']:.2f}%\n"
        relatorio += f"  Coef. variação: {metricas['coeficiente_variacao']:.4f}\n"
    
    return relatorio

def gerar_dados_csv(resultados: Dict) -> str:
    """Gera dados em formato CSV."""
    
    dados = []
    
    for var, dados_var in resultados['resultados'].items():
        for i, (valor, resultado) in enumerate(zip(dados_var['valores'], dados_var['resultados'])):
            dados.append({
                'variavel': var,
                'valor_variavel': valor,
                'resultado': resultado,
                'ponto': i + 1
            })
    
    df = pd.DataFrame(dados)
    return df.to_csv(index=False)

def executar_exemplo_original(variacao_percentual: int, num_pontos: int):
    """Executa exemplo da expressão original do notebook."""
    st.info("📋 Executando expressão original do notebook...")
    
    expressao_original = "(((A)*0.516998)/(((((B)--0.5179785) - 0.49624428))**2)* ((C) - 214.64587)+ ((0.52125835 *(D))-- 28.11027)* (B)--0.30676016)**0.5"
    valores_original = [2704.990784, 1490.750178, 45.731238, 65.533290]
    
    executar_analise_alfabetica(expressao_original, valores_original, variacao_percentual, num_pontos)

# Executar aplicação
if __name__ == "__main__":
    main()

# Informações do rodapé
st.markdown("---")
st.markdown("""
<div style='text-align: center; color: #666; padding: 20px;'>
    <p>🔬 <strong>Análise de Sensibilidade</strong> | Desenvolvido com Streamlit</p>
    <p>📊 Analise como as variáveis de uma expressão afetam o resultado final</p>
</div>
""", unsafe_allow_html=True)
