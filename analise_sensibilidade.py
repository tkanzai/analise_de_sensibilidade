"""
Módulo de Análise de Sensibilidade

Esta módulo contém a classe AnaliseSensibilidade para realizar análise 
de sensibilidade de expressões algébricas com suporte a nomes genéricos 
de variáveis e visualizações avançadas.

Autor: Baseado no notebook original
Data: 2025
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.gridspec import GridSpec
import re
import warnings
from typing import Dict, List, Union, Tuple, Optional
import sympy as sp
from scipy.optimize import minimize
import os
import io
import base64


class AnaliseSensibilidade:
    """
    Classe para realizar análise de sensibilidade de expressões algébricas.
    
    Esta classe permite analisar como as variáveis de uma expressão matemática
    afetam o resultado final, fornecendo visualizações gráficas e métricas
    quantitativas de sensibilidade.
    
    Attributes:
        expressao (str): Expressão matemática original fornecida pelo usuário
        variaveis (Dict[str, float]): Dicionário com as variáveis e seus valores
        expressao_processada (str): Expressão processada para avaliação
        valor_base (float): Valor da expressão com os parâmetros iniciais
        _simbolos_sympy (Dict): Símbolos SymPy para análise simbólica
        
    Examples:
        >>> # Usando variáveis com nomes genéricos
        >>> analisador = AnaliseSensibilidade()
        >>> variaveis = {'velocidade': 10, 'tempo': 5, 'aceleracao': 2}
        >>> analisador.definir_expressao('velocidade * tempo + 0.5 * aceleracao * tempo**2', variaveis)
        >>> analisador.executar_analise()
        
        >>> # Usando variáveis com letras do alfabeto (compatibilidade)
        >>> analisador = AnaliseSensibilidade()
        >>> analisador.definir_expressao_alfabeto('A * B + C**2', [10, 5, 3])
        >>> analisador.executar_analise()
    """
    
    def __init__(self):
        """Inicializa a classe de análise de sensibilidade."""
        self.expressao = None
        self.variaveis = {}
        self.expressao_processada = None
        self.valor_base = None
        self._simbolos_sympy = {}
        self._historico_analises = []
        
    def definir_expressao(self, expressao: str, variaveis: Dict[str, float]) -> None:
        """
        Define a expressão matemática e as variáveis para análise.
        
        Args:
            expressao (str): Expressão matemática usando nomes de variáveis.
                           Deve usar operadores Python (+, -, *, /, **, sqrt, etc.)
            variaveis (Dict[str, float]): Dicionário com nomes das variáveis e seus valores
            
        Raises:
            ValueError: Se a expressão contém variáveis não definidas
            TypeError: Se os tipos dos argumentos estão incorretos
            SyntaxError: Se a expressão tem sintaxe inválida
            
        Examples:
            >>> analisador.definir_expressao('x**2 + y*z', {'x': 2, 'y': 3, 'z': 4})
        """
        try:
            if not isinstance(expressao, str):
                raise TypeError("A expressão deve ser uma string")
            
            if not isinstance(variaveis, dict):
                raise TypeError("As variáveis devem ser fornecidas como um dicionário")
            
            if not variaveis:
                raise ValueError("Pelo menos uma variável deve ser definida")
            
            # Verificar se todos os valores são numéricos
            for nome, valor in variaveis.items():
                if not isinstance(valor, (int, float, np.number)):
                    raise TypeError(f"O valor da variável '{nome}' deve ser numérico, recebido: {type(valor)}")
                if not np.isfinite(valor):
                    raise ValueError(f"O valor da variável '{nome}' deve ser finito, recebido: {valor}")
            
            # Verificar se a expressão contém apenas variáveis definidas
            self._validar_expressao(expressao, variaveis)
            
            self.expressao = expressao
            self.variaveis = variaveis.copy()
            self.expressao_processada = self._processar_expressao(expressao)
            
            # Calcular valor base
            self.valor_base = self._avaliar_expressao(self.variaveis)
            
            # Criar símbolos SymPy para análise simbólica
            self._criar_simbolos_sympy()
            
        except Exception as e:
            self._limpar_estado()
            raise e
    
    def definir_expressao_alfabeto(self, expressao: str, valores: List[float]) -> None:
        """
        Define expressão usando variáveis alfabéticas (A, B, C, ...) para compatibilidade.
        
        Args:
            expressao (str): Expressão usando variáveis A, B, C, etc.
            valores (List[float]): Lista de valores na ordem alfabética
            
        Raises:
            ValueError: Se o número de valores não corresponde às variáveis
            
        Examples:
            >>> analisador.definir_expressao_alfabeto('A**2 + B*C', [2, 3, 4])
        """
        try:
            # Encontrar variáveis na expressão
            variaveis_encontradas = sorted(set(re.findall(r'[A-Z]', expressao)))
            
            if len(variaveis_encontradas) != len(valores):
                raise ValueError(
                    f"Número de variáveis ({len(variaveis_encontradas)}) não corresponde "
                    f"ao número de valores ({len(valores)}). "
                    f"Variáveis encontradas: {variaveis_encontradas}"
                )
            
            # Converter para dicionário
            variaveis_dict = {var: val for var, val in zip(variaveis_encontradas, valores)}
            
            # Usar o método principal
            self.definir_expressao(expressao, variaveis_dict)
            
        except Exception as e:
            raise e
    
    def executar_analise(self, variacao_percentual: float = 20, num_pontos: int = 50, 
                        salvar_figura: bool = False, nome_arquivo: str = None,
                        retornar_imagem_base64: bool = False) -> Dict:
        """
        Executa a análise de sensibilidade completa.
        
        Args:
            variacao_percentual (float): Percentual de variação (padrão: 20%)
            num_pontos (int): Número de pontos para análise (padrão: 50)
            salvar_figura (bool): Se deve salvar a figura (padrão: False)
            nome_arquivo (str): Nome do arquivo para salvar (opcional)
            retornar_imagem_base64 (bool): Se deve retornar imagem em base64 (padrão: False)
            
        Returns:
            Dict: Resultados da análise incluindo métricas de sensibilidade
            
        Raises:
            RuntimeError: Se a expressão não foi definida
        """
        if self.expressao is None:
            raise RuntimeError("Expressão não foi definida. Use definir_expressao() primeiro.")
        
        try:
            # Validar parâmetros
            self._validar_parametros_analise(variacao_percentual, num_pontos)
            
            # Executar análise
            resultados = self._calcular_sensibilidade(variacao_percentual, num_pontos)
            
            # Gerar visualizações
            imagem_base64 = self._criar_visualizacoes(
                resultados, variacao_percentual, salvar_figura, nome_arquivo, retornar_imagem_base64
            )
            
            # Calcular métricas adicionais
            metricas = self._calcular_metricas_sensibilidade(resultados)
            
            # Armazenar no histórico
            analise_completa = {
                'expressao': self.expressao,
                'variaveis': self.variaveis.copy(),
                'valor_base': self.valor_base,
                'variacao_percentual': variacao_percentual,
                'resultados': resultados,
                'metricas': metricas
            }
            
            if imagem_base64:
                analise_completa['imagem_base64'] = imagem_base64
            
            self._historico_analises.append(analise_completa)
            
            return analise_completa
            
        except Exception as e:
            raise e
    
    def calcular_derivadas_simbolicas(self) -> Dict[str, str]:
        """
        Calcula as derivadas parciais simbólicas da expressão.
        
        Returns:
            Dict[str, str]: Derivadas parciais para cada variável
            
        Raises:
            RuntimeError: Se a expressão não foi definida
            ImportError: Se SymPy não está disponível
        """
        if self.expressao is None:
            raise RuntimeError("Expressão não foi definida.")
        
        try:
            # Converter expressão para SymPy
            expr_sympy = sp.sympify(self.expressao)
            
            derivadas = {}
            for nome_var in self.variaveis.keys():
                simbolo = sp.Symbol(nome_var)
                derivada = sp.diff(expr_sympy, simbolo)
                derivadas[nome_var] = str(derivada)
            
            return derivadas
            
        except ImportError:
            raise ImportError("SymPy é necessário para análise simbólica")
        except Exception as e:
            raise RuntimeError(f"Erro no cálculo das derivadas: {str(e)}")
    
    def analisar_variavel_individual(self, nome_variavel: str, faixa_valores: Tuple[float, float], 
                                   num_pontos: int = 100) -> Dict:
        """
        Analisa o impacto de uma variável específica em uma faixa personalizada.
        
        Args:
            nome_variavel (str): Nome da variável a analisar
            faixa_valores (Tuple[float, float]): Faixa de valores (min, max)
            num_pontos (int): Número de pontos na análise
            
        Returns:
            Dict: Resultados da análise individual
        """
        if nome_variavel not in self.variaveis:
            raise ValueError(f"Variável '{nome_variavel}' não encontrada")
        
        valores_var = np.linspace(faixa_valores[0], faixa_valores[1], num_pontos)
        resultados = []
        
        for valor in valores_var:
            vars_temp = self.variaveis.copy()
            vars_temp[nome_variavel] = valor
            resultado = self._avaliar_expressao(vars_temp)
            resultados.append(resultado)
        
        return {
            'variavel': nome_variavel,
            'valores': valores_var,
            'resultados': np.array(resultados),
            'valor_original': self.variaveis[nome_variavel],
            'resultado_original': self.valor_base
        }
    
    def obter_ranking_sensibilidade(self, variacao_percentual: float = 10) -> List[Tuple[str, float]]:
        """
        Calcula um ranking das variáveis por ordem de sensibilidade.
        
        Args:
            variacao_percentual (float): Percentual para teste de sensibilidade
            
        Returns:
            List[Tuple[str, float]]: Lista ordenada (variável, sensibilidade_absoluta)
        """
        sensibilidades = []
        
        for nome_var, valor_original in self.variaveis.items():
            # Calcular impacto de variação positiva e negativa
            delta = valor_original * (variacao_percentual / 100)
            
            vars_pos = self.variaveis.copy()
            vars_neg = self.variaveis.copy()
            vars_pos[nome_var] = valor_original + delta
            vars_neg[nome_var] = valor_original - delta
            
            resultado_pos = self._avaliar_expressao(vars_pos)
            resultado_neg = self._avaliar_expressao(vars_neg)
            
            # Sensibilidade = máxima variação absoluta
            sensibilidade = max(
                abs(resultado_pos - self.valor_base),
                abs(resultado_neg - self.valor_base)
            )
            
            sensibilidades.append((nome_var, sensibilidade))
        
        # Ordenar por sensibilidade (maior primeiro)
        return sorted(sensibilidades, key=lambda x: x[1], reverse=True)
    
    def exportar_resultados(self, nome_arquivo: str = "analise_sensibilidade.txt") -> None:
        """
        Exporta os resultados da análise para um arquivo texto.
        
        Args:
            nome_arquivo (str): Nome do arquivo para exportação
        """
        if not self._historico_analises:
            raise RuntimeError("Nenhuma análise foi executada ainda")
        
        ultima_analise = self._historico_analises[-1]
        
        with open(nome_arquivo, 'w', encoding='utf-8') as f:
            f.write("=" * 60 + "\n")
            f.write("           RELATÓRIO DE ANÁLISE DE SENSIBILIDADE\n")
            f.write("=" * 60 + "\n\n")
            
            f.write(f"Expressão: {ultima_analise['expressao']}\n")
            f.write(f"Valor base: {ultima_analise['valor_base']:.6f}\n\n")
            
            f.write("VARIÁVEIS E VALORES:\n")
            f.write("-" * 30 + "\n")
            for var, val in ultima_analise['variaveis'].items():
                f.write(f"{var}: {val}\n")
            
            f.write(f"\nPARÂMETROS DA ANÁLISE:\n")
            f.write("-" * 30 + "\n")
            f.write(f"Variação percentual: {ultima_analise['variacao_percentual']}%\n")
            
            f.write(f"\nMÉTRICAS DE SENSIBILIDADE:\n")
            f.write("-" * 30 + "\n")
            for var, metricas in ultima_analise['metricas'].items():
                f.write(f"\n{var}:\n")
                f.write(f"  Sensibilidade máxima: {metricas['sensibilidade_maxima']:.6f}\n")
                f.write(f"  Impacto relativo: {metricas['impacto_relativo']:.2f}%\n")
    
    # Métodos privados
    def _validar_expressao(self, expressao: str, variaveis: Dict[str, float]) -> None:
        """Valida se a expressão é sintáticamente correta e usa apenas variáveis definidas."""
        try:
            # Teste de sintaxe básico
            compile(expressao, '<string>', 'eval')
        except SyntaxError as e:
            raise SyntaxError(f"Erro de sintaxe na expressão: {str(e)}")
        
        # Encontrar todos os identificadores na expressão
        import ast
        import operator
        
        # Operadores e funções permitidas
        operadores_permitidos = {
            ast.Add: operator.add,
            ast.Sub: operator.sub,
            ast.Mult: operator.mul,
            ast.Div: operator.truediv,
            ast.Pow: operator.pow,
            ast.USub: operator.neg,
            ast.UAdd: operator.pos,
        }
        
        funcoes_permitidas = {
            'sqrt': np.sqrt,
            'sin': np.sin,
            'cos': np.cos,
            'tan': np.tan,
            'log': np.log,
            'exp': np.exp,
            'abs': abs,
        }
        
        try:
            # Parse da expressão
            tree = ast.parse(expressao, mode='eval')
            
            # Verificar se todas as variáveis usadas estão definidas
            for node in ast.walk(tree):
                if isinstance(node, ast.Name):
                    if (node.id not in variaveis and 
                        node.id not in funcoes_permitidas and
                        node.id not in ['pi', 'e']):  # Constantes matemáticas
                        raise ValueError(f"Variável '{node.id}' não foi definida")
                        
        except ValueError:
            raise
        except Exception as e:
            raise SyntaxError(f"Erro na análise da expressão: {str(e)}")
    
    def _processar_expressao(self, expressao: str) -> str:
        """Processa a expressão para garantir compatibilidade com eval."""
        import re
        
        expressao_processada = expressao
        
        # Substituir funções matemáticas comuns - usando regex para evitar substituições indevidas
        substituicoes = [
            (r'\bsqrt\(', 'np.sqrt('),
            (r'\bsin\(', 'np.sin('),
            (r'\bcos\(', 'np.cos('),
            (r'\btan\(', 'np.tan('),
            (r'\blog\(', 'np.log('),
            (r'\bexp\(', 'np.exp('),
            (r'\bpi\b', 'np.pi'),
            (r'\be\b', 'np.e')
        ]
        
        for padrao, substituto in substituicoes:
            expressao_processada = re.sub(padrao, substituto, expressao_processada)
        
        return expressao_processada
    
    def _avaliar_expressao(self, valores: Dict[str, float]) -> float:
        """Avalia a expressão com os valores fornecidos."""
        try:
            # Criar contexto seguro para eval com numpy
            contexto_seguro = {
                'np': np,
                '__builtins__': {},
                'sqrt': np.sqrt,
                'sin': np.sin,
                'cos': np.cos,
                'tan': np.tan,
                'log': np.log,
                'exp': np.exp,
                'abs': abs,
                'pi': np.pi,
                'e': np.e
            }
            # Adicionar valores das variáveis
            contexto_seguro.update(valores)
            
            resultado = eval(self.expressao_processada, contexto_seguro)
            
            if not np.isfinite(resultado):
                raise ValueError(f"Resultado não finito: {resultado}")
                
            return float(resultado)
            
        except ZeroDivisionError:
            raise ZeroDivisionError("Divisão por zero na avaliação da expressão")
        except OverflowError:
            raise OverflowError("Overflow na avaliação da expressão")
        except Exception as e:
            raise RuntimeError(f"Erro na avaliação da expressão: {str(e)}")
    
    def _criar_simbolos_sympy(self) -> None:
        """Cria símbolos SymPy para análise simbólica."""
        try:
            import sympy as sp
            self._simbolos_sympy = {nome: sp.Symbol(nome) for nome in self.variaveis.keys()}
        except ImportError:
            warnings.warn("SymPy não está disponível. Análise simbólica desabilitada.")
    
    def _validar_parametros_analise(self, variacao_percentual: float, num_pontos: int) -> None:
        """Valida os parâmetros da análise."""
        if not isinstance(variacao_percentual, (int, float)) or variacao_percentual <= 0:
            raise ValueError("variacao_percentual deve ser um número positivo")
        
        if not isinstance(num_pontos, int) or num_pontos < 2:
            raise ValueError("num_pontos deve ser um inteiro >= 2")
        
        if variacao_percentual > 100:
            warnings.warn("Variação percentual muito alta pode causar instabilidade numérica")
    
    def _calcular_sensibilidade(self, variacao_percentual: float, num_pontos: int) -> Dict:
        """Calcula a sensibilidade para todas as variáveis."""
        resultados = {}
        
        for nome_var, valor_original in self.variaveis.items():
            # Calcular faixa de variação
            delta = valor_original * (variacao_percentual / 100)
            valor_min = valor_original - delta
            valor_max = valor_original + delta
            
            # Criar array de valores
            valores_var = np.linspace(valor_min, valor_max, num_pontos)
            resultados_var = []
            
            # Calcular resultado para cada valor
            for valor in valores_var:
                vars_temp = self.variaveis.copy()
                vars_temp[nome_var] = valor
                try:
                    resultado = self._avaliar_expressao(vars_temp)
                    resultados_var.append(resultado)
                except Exception as e:
                    warnings.warn(f"Erro ao avaliar {nome_var}={valor}: {str(e)}")
                    resultados_var.append(np.nan)
            
            resultados[nome_var] = {
                'valores': valores_var,
                'resultados': np.array(resultados_var),
                'valor_original': valor_original
            }
        
        return resultados
    
    def _calcular_metricas_sensibilidade(self, resultados: Dict) -> Dict:
        """Calcula métricas quantitativas de sensibilidade."""
        metricas = {}
        
        for nome_var, dados in resultados.items():
            resultados_validos = dados['resultados'][~np.isnan(dados['resultados'])]
            
            if len(resultados_validos) > 0:
                # Sensibilidade máxima (maior desvio absoluto)
                sens_max = np.max(np.abs(resultados_validos - self.valor_base))
                
                # Impacto relativo percentual
                if self.valor_base != 0:
                    impacto_rel = (sens_max / abs(self.valor_base)) * 100
                else:
                    impacto_rel = float('inf')
                
                # Coeficiente de variação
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
    
    def _criar_visualizacoes(self, resultados: Dict, variacao_percentual: float, 
                           salvar_figura: bool, nome_arquivo: str, retornar_imagem_base64: bool) -> str:
        """Cria as visualizações da análise."""
        num_variaveis = len(self.variaveis)
        
        # Configurar layout
        num_cols = min(2, num_variaveis)
        num_rows = int(np.ceil(num_variaveis / num_cols))
        
        # Configurar matplotlib para não mostrar a janela
        plt.ioff()
        
        fig = plt.figure(figsize=(7*num_cols, 5*num_rows + 4))
        gs = GridSpec(num_rows + 1, num_cols, figure=fig)
        
        # Plotar gráficos individuais
        for i, (nome_var, dados) in enumerate(resultados.items()):
            row = i // num_cols
            col = i % num_cols
            
            ax = fig.add_subplot(gs[row, col])
            
            # Filtrar valores válidos
            mask_valido = ~np.isnan(dados['resultados'])
            valores_validos = dados['valores'][mask_valido]
            resultados_validos = dados['resultados'][mask_valido]
            
            if len(valores_validos) > 0:
                ax.plot(valores_validos, resultados_validos, 'b-', linewidth=2, label='Resposta')
                ax.axvline(x=dados['valor_original'], color='r', linestyle='--', 
                          label='Valor original', alpha=0.7)
                ax.axhline(y=self.valor_base, color='r', linestyle='--', alpha=0.7)
                
                ax.set_title(f'Sensibilidade: {nome_var}')
                ax.set_xlabel(f'{nome_var}')
                ax.set_ylabel('Resultado')
                ax.grid(True, alpha=0.3)
                ax.legend()
        
        # Criar mapa de calor de impactos
        self._criar_mapa_calor(fig, gs, resultados, num_rows, num_cols, variacao_percentual)
        
        # Adicionar informações
        self._adicionar_informacoes_figura(fig)
        
        plt.tight_layout()
        plt.suptitle(f'Análise de Sensibilidade - Variação: ±{variacao_percentual}%', 
                    fontsize=16, y=0.98)
        
        imagem_base64 = None
        
        if salvar_figura:
            nome_final = nome_arquivo or f"analise_sensibilidade_{len(self._historico_analises)+1}.png"
            plt.savefig(nome_final, dpi=300, bbox_inches='tight', facecolor='white')
        
        if retornar_imagem_base64:
            # Salvar imagem em buffer
            buffer = io.BytesIO()
            plt.savefig(buffer, format='png', dpi=150, bbox_inches='tight', facecolor='white')
            buffer.seek(0)
            
            # Converter para base64
            imagem_base64 = base64.b64encode(buffer.getvalue()).decode()
            buffer.close()
        
        plt.close(fig)  # Fechar a figura para liberar memória
        plt.ion()       # Reativar modo interativo
        
        return imagem_base64
    
    def _criar_mapa_calor(self, fig, gs, resultados: Dict, num_rows: int, num_cols: int, 
                         variacao_percentual: float) -> None:
        """Cria o mapa de calor dos impactos."""
        # Calcular impactos para o mapa de calor
        impactos = []
        nomes_vars = []
        
        for nome_var, dados in resultados.items():
            resultados_validos = dados['resultados'][~np.isnan(dados['resultados'])]
            
            if len(resultados_validos) > 0:
                impacto_min = ((np.min(resultados_validos) - self.valor_base) / 
                              abs(self.valor_base) * 100) if self.valor_base != 0 else 0
                impacto_max = ((np.max(resultados_validos) - self.valor_base) / 
                              abs(self.valor_base) * 100) if self.valor_base != 0 else 0
                
                impactos.append([impacto_min, impacto_max])
                nomes_vars.append(nome_var)
        
        if impactos:
            ax_heat = fig.add_subplot(gs[num_rows, :])
            
            # Criar mapa de calor
            impactos_array = np.array(impactos)
            vmax = max(abs(np.min(impactos_array)), abs(np.max(impactos_array)))
            
            if vmax > 0:
                sns.heatmap(impactos_array,
                           annot=True,
                           fmt='.2f',
                           cmap='RdBu_r',
                           center=0,
                           vmin=-vmax,
                           vmax=vmax,
                           xticklabels=['Mínimo', 'Máximo'],
                           yticklabels=nomes_vars,
                           cbar_kws={'label': 'Impacto (% variação no resultado)'},
                           ax=ax_heat)
                
                ax_heat.set_title(f'Mapa de Impacto (±{variacao_percentual}% nas variáveis)')
    
    def _adicionar_informacoes_figura(self, fig) -> None:
        """Adiciona informações da análise na figura."""
        info_text = f"Expressão: {self.expressao}\n"
        info_text += "Valores das variáveis:\n"
        for nome, valor in self.variaveis.items():
            info_text += f"  {nome} = {valor:.4f}\n"
        info_text += f"Valor base = {self.valor_base:.6f}"
        
        fig.text(0.02, 0.02, info_text, fontsize=10, 
                bbox=dict(boxstyle="round,pad=0.3", facecolor='lightgray', alpha=0.8),
                verticalalignment='bottom')
    
    def _limpar_estado(self) -> None:
        """Limpa o estado da instância em caso de erro."""
        self.expressao = None
        self.variaveis = {}
        self.expressao_processada = None
        self.valor_base = None
        self._simbolos_sympy = {}
    
    def __str__(self) -> str:
        """Representação string da instância."""
        if self.expressao is None:
            return "AnaliseSensibilidade(expressão não definida)"
        
        return (f"AnaliseSensibilidade(\n"
                f"  expressão='{self.expressao}',\n"
                f"  variáveis={list(self.variaveis.keys())},\n"
                f"  valor_base={self.valor_base:.6f}\n"
                f")")
    
    def __repr__(self) -> str:
        """Representação técnica da instância."""
        return self.__str__()


# Função auxiliar para facilitar o uso
def analisar_sensibilidade_rapida(expressao: str, variaveis: Dict[str, float], 
                                 variacao_percentual: float = 20, num_pontos: int = 50) -> Dict:
    """
    Função auxiliar para realizar análise de sensibilidade rápida.
    
    Args:
        expressao (str): Expressão matemática
        variaveis (Dict[str, float]): Dicionário de variáveis
        variacao_percentual (float): Percentual de variação
        num_pontos (int): Número de pontos
        
    Returns:
        Dict: Resultados da análise
    """
    analisador = AnaliseSensibilidade()
    analisador.definir_expressao(expressao, variaveis)
    return analisador.executar_analise(variacao_percentual, num_pontos)


if __name__ == "__main__":
    # Exemplo de uso
    print("🔬 Análise de Sensibilidade - Exemplo de Uso")
    print("=" * 50)
    
    # Exemplo simples
    analisador = AnaliseSensibilidade()
    
    # Definir expressão
    expressao = "x**2 + y*z"
    variaveis = {"x": 2.0, "y": 3.0, "z": 1.5}
    
    try:
        analisador.definir_expressao(expressao, variaveis)
        print(f"✓ Expressão definida: {expressao}")
        print(f"✓ Valor base: {analisador.valor_base:.4f}")
        
        # Executar análise
        resultados = analisador.executar_analise(variacao_percentual=25, num_pontos=30)
        
        print("\n📊 Ranking de sensibilidade:")
        ranking = analisador.obter_ranking_sensibilidade()
        for i, (var, sens) in enumerate(ranking, 1):
            print(f"{i}. {var}: {sens:.4f}")
        
        print("\n✅ Exemplo executado com sucesso!")
        
    except Exception as e:
        print(f"❌ Erro: {e}")
