import math
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from scipy import stats
from utils.componentes_ui import registrar_resultado_analisis, renderizar_flujo_pedagogico


def _dibujar_tablero_dos_dados():
    """Dibuja el espacio muestral de 2 dados (36 casos) resaltando suma <= 7."""
    fig, ax = plt.subplots(figsize=(5.4, 4.4))
    favorables = 0
    for d1 in range(1, 7):
        for d2 in range(1, 7):
            suma = d1 + d2
            es_fav = suma <= 7
            if es_fav:
                favorables += 1
            color = '#72b7b2' if es_fav else '#f0f2f6'
            rect = patches.Rectangle((d2 - 0.5, d1 - 0.5), 1, 1, facecolor=color, edgecolor='#333333', linewidth=1)
            ax.add_patch(rect)
            ax.text(d2, d1, f"({d1},{d2})\nS={suma}", ha='center', va='center', fontsize=7.5,
                    fontweight='bold' if es_fav else 'normal', color='#111111')

    ax.set_xlim(0.5, 6.5)
    ax.set_ylim(0.5, 6.5)
    ax.set_xticks(range(1, 7))
    ax.set_yticks(range(1, 7))
    ax.set_xlabel("Dado 2")
    ax.set_ylabel("Dado 1")
    ax.invert_yaxis()
    ax.set_title(f"Espacio Muestral S (36 casos) — Verde: Suma ≤ 7 ({favorables}/36)")
    plt.tight_layout()
    return fig


def _dibujar_venn_teoria():
    """Dibuja dos diagramas de Venn: eventos compatibles vs. mutuamente excluyentes."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.8, 3.2))

    ax1.add_patch(patches.Rectangle((0.05, 0.08), 0.9, 0.82, fill=True, facecolor='#f8f9fa', edgecolor='#333333', lw=1.2))
    ax1.text(0.88, 0.83, "S", fontweight='bold', fontsize=10)
    c1_a = patches.Circle((0.40, 0.48), 0.25, facecolor='#4c78a8', alpha=0.45, edgecolor='#1b365d', lw=1.5)
    c1_b = patches.Circle((0.60, 0.48), 0.25, facecolor='#e45756', alpha=0.45, edgecolor='#8c1d18', lw=1.5)
    ax1.add_patch(c1_a)
    ax1.add_patch(c1_b)
    ax1.text(0.30, 0.48, "A", fontsize=11, fontweight='bold', ha='center')
    ax1.text(0.70, 0.48, "B", fontsize=11, fontweight='bold', ha='center')
    ax1.text(0.50, 0.48, "A ∩ B", fontsize=9, fontweight='bold', ha='center', color='#111111')
    ax1.set_title("1. Eventos Compatibles (A ∩ B ≠ Ø)\nP(A ∪ B) = P(A) + P(B) - P(A ∩ B)", fontsize=9.5)
    ax1.axis('off')

    ax2.add_patch(patches.Rectangle((0.05, 0.08), 0.9, 0.82, fill=True, facecolor='#f8f9fa', edgecolor='#333333', lw=1.2))
    ax2.text(0.88, 0.83, "S", fontweight='bold', fontsize=10)
    c2_a = patches.Circle((0.30, 0.48), 0.20, facecolor='#4c78a8', alpha=0.5, edgecolor='#1b365d', lw=1.5)
    c2_b = patches.Circle((0.70, 0.48), 0.20, facecolor='#2ca02c', alpha=0.5, edgecolor='#145214', lw=1.5)
    ax2.add_patch(c2_a)
    ax2.add_patch(c2_b)
    ax2.text(0.30, 0.48, "A", fontsize=11, fontweight='bold', ha='center')
    ax2.text(0.70, 0.48, "B", fontsize=11, fontweight='bold', ha='center')
    ax2.text(0.50, 0.20, "A ∩ B = Ø", fontsize=9, fontweight='bold', ha='center', color='#555555')
    ax2.set_title("2. Mutuamente Excluyentes (Disjuntos)\nP(A ∪ B) = P(A) + P(B)", fontsize=9.5)
    ax2.axis('off')

    plt.tight_layout()
    return fig


def _dibujar_arbol_dependencia():
    """Dibuja un diagrama de árbol comparando eventos independientes vs. dependientes."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 3.8))

    def dibujar_rama(ax, titulo, p1_a, p1_b, p2_aa, p2_ab, subtitulo):
        ax.set_xlim(0, 12.2)
        ax.set_ylim(0, 10)
        ax.axis('off')
        ax.set_title(titulo, fontsize=10, fontweight='bold', pad=8)

        estilo_prob = dict(boxstyle='round,pad=0.18', fc='white', ec='none', alpha=0.9)

        ax.plot([1.2, 4.4], [5.0, 7.4], 'k-', lw=1.4)
        ax.plot([1.2, 4.4], [5.0, 2.6], 'k-', lw=1.4)
        ax.text(0.8, 5.0, "Inicio", va='center', ha='center', fontsize=9,
                bbox=dict(boxstyle='round,pad=0.3', fc='#eef4fa', ec='#4c78a8'))

        ax.text(2.6, 6.65, p1_a, fontsize=8.5, color='#1b365d', fontweight='bold', ha='center', bbox=estilo_prob)
        ax.text(2.6, 3.15, p1_b, fontsize=8.5, color='#8c1d18', fontweight='bold', ha='center', bbox=estilo_prob)

        ax.text(4.6, 7.4, "1ª Roja", va='center', ha='left', fontsize=9,
                bbox=dict(boxstyle='round,pad=0.3', fc='#d9e8f5', ec='#1b365d'))
        ax.text(4.6, 2.6, "1ª Azul", va='center', ha='left', fontsize=9,
                bbox=dict(boxstyle='round,pad=0.3', fc='#fadbd8', ec='#8c1d18'))

        ax.plot([6.3, 9.7], [7.4, 8.9], 'k-', lw=1.3)
        ax.plot([6.3, 9.7], [7.4, 5.9], 'k-', lw=1.3)

        ax.text(7.9, 8.55, p2_aa, fontsize=8.5, color='#1b365d', fontweight='bold', ha='center', bbox=estilo_prob)
        ax.text(7.9, 6.10, p2_ab, fontsize=8.5, color='#8c1d18', fontweight='bold', ha='center', bbox=estilo_prob)

        ax.text(9.9, 8.9, "2ª Roja", fontsize=9, va='center', ha='left', fontweight='bold', color='#1b365d')
        ax.text(9.9, 5.9, "2ª Azul", fontsize=9, va='center', ha='left', fontweight='bold', color='#8c1d18')

        ax.text(6.1, 0.7, subtitulo, ha='center', fontsize=8.5, style='italic', color='#333333')

    dibujar_rama(
        ax1,
        "A. Independientes (Con reemplazo)",
        "3/5", "2/5", "P(R2 | R1) = 3/5", "P(A2 | R1) = 2/5",
        "La 2ª extracción mantiene las mismas probabilidades."
    )
    dibujar_rama(
        ax2,
        "B. Dependientes (Sin reemplazo)",
        "3/5", "2/5", "P(R2 | R1) = 2/4", "P(A2 | R1) = 2/4",
        "Al no devolver la 1ª bola, cambia el espacio muestral."
    )
    plt.tight_layout()
    return fig


def _dibujar_uniforme_y_exponencial():
    """Dibuja lado a lado la distribución Uniforme Continua U(a,b) y la Exponencial Exp(λ)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.0, 3.2))

    # Panel 1: Uniforme Continua U(10, 30)
    a, b = 10, 30
    h = 1 / (b - a)
    ax1.plot([5, a, a, b, b, 35], [0, 0, h, h, 0, 0], color='#1b365d', lw=2)
    ax1.fill_between([14, 22], [h, h], color='#72b7b2', alpha=0.6, label='P(14 ≤ X ≤ 22) = 0.40')
    ax1.set_ylim(0, h * 1.45)
    ax1.set_xticks([a, 14, 22, b])
    ax1.set_xticklabels(['a=10', '14', '22', 'b=30'])
    ax1.set_yticks([0, h])
    ax1.set_yticklabels(['0', '1/(b-a)'])
    ax1.set_title("Uniforme Continua U(a, b)", fontsize=9.5, fontweight='bold')
    ax1.legend(fontsize=8, loc='upper right')
    ax1.grid(True, linestyle='--', alpha=0.3)

    # Panel 2: Exponencial Exp(λ = 0.5)
    x_exp = np.linspace(0, 10, 300)
    lam = 0.5
    y_exp = lam * np.exp(-lam * x_exp)
    ax2.plot(x_exp, y_exp, color='#8c1d18', lw=2)
    xf = np.linspace(0, 2, 150)
    ax2.fill_between(xf, lam * np.exp(-lam * xf), color='#e45756', alpha=0.55, label='P(X ≤ 2) = 1 - e⁻¹ = 0.632')
    ax2.set_title("Exponencial Exp(λ = 0.5)", fontsize=9.5, fontweight='bold')
    ax2.set_xlabel("Tiempo entre eventos (x)")
    ax2.legend(fontsize=8, loc='upper right')
    ax2.grid(True, linestyle='--', alpha=0.3)

    plt.tight_layout()
    return fig


def _dibujar_venn_dinamico(pa: float, pb: float, p_inter: float):
    """Dibuja un diagrama de Venn dinámico para la pestaña práctica."""
    fig, ax = plt.subplots(figsize=(5.6, 3.6))
    ax.add_patch(patches.Rectangle((0.05, 0.06), 0.9, 0.86, fill=True, facecolor='#f8f9fa', edgecolor='#333333', lw=1.3))
    ax.text(0.91, 0.86, "S = 1", fontweight='bold', fontsize=9.5, ha='right')

    dist = 0.22 if p_inter > 0 else 0.42
    c_a = patches.Circle((0.50 - dist / 2, 0.50), 0.23, facecolor='#4c78a8', alpha=0.45, edgecolor='#1b365d', lw=1.6)
    c_b = patches.Circle((0.50 + dist / 2, 0.50), 0.23, facecolor='#e45756', alpha=0.45, edgecolor='#8c1d18', lw=1.6)
    ax.add_patch(c_a)
    ax.add_patch(c_b)

    solo_a = max(0.0, pa - p_inter)
    solo_b = max(0.0, pb - p_inter)
    ninguno = max(0.0, 1.0 - (pa + pb - p_inter))

    ax.text(0.50 - dist / 2 - 0.08, 0.50, f"Solo A\n{solo_a:.3f}", ha='center', va='center', fontsize=8.5, fontweight='bold')
    ax.text(0.50 + dist / 2 + 0.08, 0.50, f"Solo B\n{solo_b:.3f}", ha='center', va='center', fontsize=8.5, fontweight='bold')
    if p_inter > 0:
        ax.text(0.50, 0.50, f"A ∩ B\n{p_inter:.3f}", ha='center', va='center', fontsize=8.5, fontweight='bold', color='#111111')
    else:
        ax.text(0.50, 0.22, "A ∩ B = 0 (Disjuntos)", ha='center', fontsize=8.5, color='#555555')

    ax.text(0.10, 0.12, f"Fuera (A ∪ B)ᶜ = {ninguno:.3f}", fontsize=8.5, color='#333333')
    ax.set_title(f"Diagrama de Venn — P(A ∪ B) = {pa + pb - p_inter:.4f}", fontsize=10)
    ax.axis('off')
    plt.tight_layout()
    return fig


def _vista_teoria():
    st.header("Fundamento Teórico Completo: Conteo, Probabilidad y Distribuciones")
    st.markdown(
        "Esta guía desarrolla paso a paso toda la base teórica de la probabilidad, explicando el **significado exacto de cada símbolo y término en las fórmulas**, "
        "junto con esquemas visuales y ejemplos aplicados."
    )

    # ==========================================================================
    # SECCIÓN 1: ESPACIO MUESTRAL Y PROBABILIDAD CLÁSICA
    # ==========================================================================
    st.subheader("1. Experimento Aleatorio, Espacio Muestral (S) y Regla de Laplace")
    c_esp1, c_esp2 = st.columns([1.15, 1])

    with c_esp1:
        st.markdown(r"""
        * **Experimento aleatorio:** Proceso cuyo resultado no puede predecirse con certeza antes de ejecutarse.
        * **Espacio muestral ($S$):** Conjunto de todos los resultados elementales posibles.
        * **Evento ($A \subseteq S$):** Subconjunto del espacio muestral de interés.
        * **Probabilidad Clásica (Regla de Laplace):** Cuando todos los resultados de $S$ son equiprobables:
          $$P(A) = \frac{n(A)}{n(S)} = \frac{\text{Casos favorables a } A}{\text{Total de casos posibles en } S}$$
        * **Axiomas:** $0 \le P(A) \le 1$, $\; P(S) = 1$, $\; P(A^c) = 1 - P(A)$.
        """)
        st.success(r"""
        **Ejemplo intercalado (Lanzamiento de dos dados):**
        Al lanzar dos dados legales, $n(S) = 6 \times 6 = \mathbf{36}$ parejas posibles.
        * Probabilidad de que la suma sea $\le 7$ ($21$ casillas verdes en el tablero):
          $$P(\text{Suma} \le 7) = \frac{21}{36} = \frac{7}{12} \approx \mathbf{0.5833\;(58.33\%)}$$
        """)

    with c_esp2:
        st.pyplot(_dibujar_tablero_dos_dados())

    st.divider()

    # ==========================================================================
    # SECCIÓN 2: TÉCNICAS DE CONTEO
    # ==========================================================================
    st.subheader("2. Técnicas de Conteo (Análisis Combinatorio Completo)")
    st.markdown(r"""
    * **Principio Fundamental de la Multiplicación:** Si una tarea tiene $k$ etapas con $n_1, n_2, \dots, n_k$ opciones cada una, el total es $N = n_1 \times n_2 \times \dots \times n_k$.
    * **Factorial ($n!$):** $n! = n \times (n-1) \times \dots \times 2 \times 1$, con $0! = 1$.
    """)

    tc1, tc2 = st.columns(2)
    with tc1:
        st.markdown("#### A. SÍ importa el orden (Permutaciones y Variaciones)")
        st.markdown(r"""
        1. **Permutaciones sin repetición:**
           $$P(n, r) = \frac{n!}{(n - r)!} \qquad (\text{Si } r = n \implies P_n = n!)$$
           * *Términos:* $n$ = total de elementos distintos; $r$ = puestos ordenados a llenar.
           * *Ejemplo:* Presidente, Secretario y Tesorero entre $8$ candidatos: $P(8, 3) = \frac{8!}{5!} = \mathbf{336}$.
        2. **Variaciones / Permutaciones con repetición libre:**
           $$VR(n, r) = n^r$$
           * *Términos:* $n$ = símbolos disponibles en cada posición; $r$ = longitud de la secuencia.
           * *Ejemplo:* Claves de $4$ dígitos ($0$ al $9$) pudiendo repetir: $10^4 = \mathbf{10.000}$.
        3. **Permutaciones con elementos repetidos (indistinguibles):**
           $$PR_n^{n_1, n_2, \dots, n_k} = \frac{n!}{n_1! \cdot n_2! \cdots n_k!}$$
           * *Términos:* $n$ = total de objetos; $n_1, \dots, n_k$ = multiplicidad de cada grupo idéntico.
           * *Ejemplo:* Anagramas con las $11$ letras de **`ESTADISTICA`** (`S`=2, `T`=2, `A`=2, `I`=2): $\frac{11!}{2!\cdot 2!\cdot 2!\cdot 2!} = \mathbf{2.494.800}$.
        4. **Permutaciones circulares:** $PC_n = (n - 1)!$
           * *Ejemplo:* Sentar $6$ personas en mesa redonda: $(6-1)! = \mathbf{120}$.
        """)

    with tc2:
        st.markdown("#### B. NO importa el orden (Combinaciones)")
        st.markdown(r"""
        5. **Combinaciones sin repetición:**
           $$C(n, r) = \binom{n}{r} = \frac{n!}{r! \cdot (n - r)!}$$
           * *Términos:* $n$ = tamaño del conjunto; $r$ = tamaño del subconjunto sin orden.
           * *Ejemplo:* Comité de $3$ estudiantes entre $10$: $\binom{10}{3} = \mathbf{120}$.
        6. **Combinaciones con repetición:**
           $$CR(n, r) = \binom{n + r - 1}{r} = \frac{(n + r - 1)!}{r! \cdot (n - 1)!}$$
           * *Términos:* $n$ = tipos o categorías disponibles; $r$ = unidades seleccionadas pudiendo repetir tipo.
           * *Ejemplo:* Comprar $r = 4$ empanadas entre $n = 3$ sabores (Carne, Pollo, Queso) pudiendo repetir sabor: $\binom{3 + 4 - 1}{4} = \binom{6}{4} = \mathbf{15}$.
        """)

    st.divider()

    # ==========================================================================
    # SECCIÓN 3: REGLA DE LA ADICIÓN Y DIAGRAMAS DE VENN
    # ==========================================================================
    st.subheader(r"3. Regla de la Adición — Unión de Eventos ($A \cup B$) y Diagramas de Venn")
    st.pyplot(_dibujar_venn_teoria())

    va1, va2 = st.columns(2)
    with va1:
        st.info(r"""
        **1. Eventos Compatibles ($A \cap B \neq \emptyset$):**
        $$P(A \cup B) = P(A) + P(B) - P(A \cap B)$$
        * *Ejemplo:* En $30$ alumnos, $18$ aprueban Matemáticas ($A$), $15$ Estadística ($B$) y $10$ ambas ($A \cap B$):
          $$P(A \cup B) = \frac{18}{30} + \frac{15}{30} - \frac{10}{30} = \frac{23}{30} \approx \mathbf{76.67\%}$$
        """)
    with va2:
        st.info(r"""
        **2. Eventos Mutuamente Excluyentes ($A \cap B = \emptyset$):**
        $$P(A \cup B) = P(A) + P(B)$$
        * *Ejemplo:* Al lanzar un dado, sacar **$2$** ($1/6$) o **impar** ($3/6$):
          $$P(A \cup B) = \frac{1}{6} + \frac{3}{6} = \frac{4}{6} \approx \mathbf{66.67\%}$$
        """)

    st.divider()

    # ==========================================================================
    # SECCIÓN 4: CONDICIONAL, DEPENDENCIA/INDEPENDENCIA Y MULTIPLICACIÓN
    # ==========================================================================
    st.subheader(r"4. Probabilidad Condicional y Regla de la Multiplicación ($A \cap B$)")
    st.markdown(r"""
    * **Probabilidad Condicional:** $P(A \mid B) = \frac{P(A \cap B)}{P(B)}$ (con $P(B) > 0$).
    """)
    st.pyplot(_dibujar_arbol_dependencia())

    vm1, vm2 = st.columns(2)
    with vm1:
        st.success(r"""
        **A. Eventos Independientes (Regla de la Multiplicación Simple)**

        **1. Condición:** El resultado de $A$ no altera a $B$: $P(B \mid A) = P(B)$.

        **2. Demostración:** Sustituyendo $P(B \mid A) = P(B)$ en $P(A \cap B) = P(A)\cdot P(B \mid A)$:
        $$P(A \cap B) = P(A) \cdot P(B)$$

        * *Ejemplo (Urna con $3$ rojas y $2$ azules, CON reemplazo):*
          $$P(R_1 \cap R_2) = \frac{3}{5} \times \frac{3}{5} = \frac{9}{25} = \mathbf{0.36\;(36\%)}$$
        """)

    with vm2:
        st.success(r"""
        **B. Eventos Dependientes (Regla General de la Multiplicación)**

        **1. Condición:** La ocurrencia de $A$ modifica a $B$: $P(B \mid A) \neq P(B)$.

        **2. Demostración:** Despejando de la probabilidad condicional:
        $$P(A \cap B) = P(A) \cdot P(B \mid A) = P(B) \cdot P(A \mid B)$$

        * *Ejemplo (La misma urna, SIN reemplazo):*
          $$P(R_1 \cap R_2) = \frac{3}{5} \times \frac{2}{4} = \frac{6}{20} = \mathbf{0.30\;(30\%)}$$
        """)

    st.divider()

    # ==========================================================================
    # SECCIÓN 5: TEOREMA DE BAYES
    # ==========================================================================
    st.subheader("5. Ley de Probabilidad Total y Teorema de Bayes")
    st.markdown(r"""
    Si $H_1, H_2, \dots, H_k$ forman una partición del espacio muestral (causas excluyentes) y $E$ es una evidencia observada:
    $$P(E) = \sum_{i=1}^{k} P(H_i) \cdot P(E \mid H_i) \qquad \Longrightarrow \qquad P(H_j \mid E) = \frac{P(H_j) \cdot P(E \mid H_j)}{\sum_{i=1}^{k} P(H_i) \cdot P(E \mid H_i)}$$
    * **Significado de términos:** $P(H_j)$ = probabilidad *a priori* de la causa $j$; $P(E \mid H_j)$ = verosimilitud de observar $E$ si ocurrió $H_j$; $P(E)$ = probabilidad total de la evidencia; $P(H_j \mid E)$ = probabilidad *a posteriori* actualizada.
    """)

    st.divider()

    # ==========================================================================
    # SECCIÓN 6: DISTRIBUCIONES DISCRETAS (6 MODELOS + SIGNIFICADO DE CADA TÉRMINO)
    # ==========================================================================
    st.subheader("6. Distribuciones de Probabilidad Discretas (Desglose Término a Término)")
    st.markdown("Una variable aleatoria discreta toma valores contables. A continuación se detallan sus **6 modelos fundamentales** y el significado de cada término de sus ecuaciones:")

    dd1, dd2, dd3 = st.columns(3)
    with dd1:
        st.info(r"""
        #### 1. Distribución de Bernoulli
        $$X \sim \text{Bern}(p)$$
        Modela **un único ensayo ($n=1$)** con dos resultados posibles: Éxito ($X=1$) o Fracaso ($X=0$).
        $$P(X = x) = p^x (1 - p)^{1 - x}, \quad x \in \{0, 1\}$$
        * **$p$:** Probabilidad de éxito en el ensayo.
        * **$1 - p = q$:** Probabilidad de fracaso.
        * **Media y Varianza:** $\mu = p$, $\quad \sigma^2 = p(1 - p)$.
        * *Ejemplo:* Lanzar una moneda cargada con $p = 0.6$ de cara: $P(X=1) = \mathbf{0.60}$.
        """)

    with dd2:
        st.info(r"""
        #### 2. Distribución Binomial
        $$X \sim \text{Bin}(n, p)$$
        Cuenta el número de éxitos $x$ en **$n$ ensayos independientes** con probabilidad constante $p$.
        $$P(X = x) = \binom{n}{x} p^x (1 - p)^{n - x}$$
        * **$n$:** Número total de ensayos fijos.
        * **$x$:** Número de éxitos buscados ($0 \le x \le n$).
        * **$\binom{n}{x}$:** Formas de ubicar los $x$ éxitos en los $n$ intentos.
        * **$p^x$:** Probabilidad conjunta de los $x$ éxitos.
        * **$(1-p)^{n-x}$:** Probabilidad conjunta de los $n-x$ fracasos.
        * **Media y Varianza:** $\mu = np$, $\quad \sigma^2 = np(1 - p)$.
        * *Ejemplo:* Si $p=0.7$ de aprobar, en $n=5$ alumnos, $P(X=4) = \binom{5}{4}(0.7)^4(0.3)^1 = \mathbf{0.3602}$.
        """)

    with dd3:
        st.info(r"""
        #### 3. Distribución Geométrica
        $$X \sim \text{Geom}(p)$$
        **Caso especial de la Binomial:** cuenta en qué ensayo $x$ ocurre el **primer éxito** tras $x-1$ fracasos.
        $$P(X = x) = (1 - p)^{x - 1} \cdot p, \quad x = 1, 2, 3, \dots$$
        * **$x$:** Número del intento en que aparece el primer éxito.
        * **$(1-p)^{x-1}$:** Probabilidad de fallar los primeros $x-1$ intentos seguidos.
        * **$p$:** Probabilidad de acertar finalmente en el intento $x$.
        * **Media y Varianza:** $\mu = \frac{1}{p}$, $\quad \sigma^2 = \frac{1 - p}{p^2}$.
        * *Ejemplo:* Si la prob. de encestar es $p=0.25$, prob. de encestar por primera vez en el tiro $x=3$: $(0.75)^2(0.25) = \mathbf{0.1406}$.
        """)

    dd4, dd5, dd6 = st.columns(3)
    with dd4:
        st.info(r"""
        #### 4. Distribución Binomial Negativa
        $$X \sim \text{BN}(r, p)$$
        **Generalización de la Geométrica:** cuenta el total de ensayos $x$ necesarios hasta conseguir **$r$ éxitos**.
        $$P(X = x) = \binom{x - 1}{r - 1} p^r (1 - p)^{x - r}, \quad x \ge r$$
        * **$r$:** Número fijo de éxitos requeridos.
        * **$x$:** Ensayo en el que se completa el $r$-ésimo éxito.
        * **$\binom{x-1}{r-1}$:** Formas de repartir los $r-1$ éxitos previos en los primeros $x-1$ ensayos (el último siempre es éxito).
        * **Media y Varianza:** $\mu = \frac{r}{p}$, $\quad \sigma^2 = \frac{r(1 - p)}{p^2}$.
        * *Ejemplo:* Probabilidad de necesitar $x=5$ llamadas para cerrar $r=2$ ventas ($p=0.3$): $\binom{4}{1}(0.3)^2(0.7)^3 = \mathbf{0.1235}$.
        """)

    with dd5:
        st.info(r"""
        #### 5. Distribución Hipergeométrica
        $$X \sim \text{Hiper}(N, K, n)$$
        Muestreo **SIN reemplazo** (eventos **dependientes**) desde una población finita.
        $$P(X = x) = \frac{\binom{K}{x} \binom{N - K}{n - x}}{\binom{N}{n}}$$
        * **$N$:** Tamaño total de la población finita.
        * **$K$:** Total de elementos con la característica de éxito en la población.
        * **$n$:** Tamaño de la muestra extraída sin devolución.
        * **$\binom{K}{x}$:** Formas de elegir $x$ éxitos de los $K$ disponibles.
        * **$\binom{N-K}{n-x}$:** Formas de elegir $n-x$ fracasos de los $N-K$ restantes.
        * **$\binom{N}{n}$:** Total de muestras posibles de tamaño $n$.
        * **Media:** $\mu = n\frac{K}{N}$.
        * *Ejemplo:* Caja con $N=10$ bombillos ($K=3$ fundidos), sacamos $n=4$: $P(X=2) = \frac{\binom{3}{2}\binom{7}{2}}{\binom{10}{4}} = \mathbf{0.3000}$.
        """)

    with dd6:
        st.info(r"""
        #### 6. Distribución de Poisson
        $$X \sim \text{Pois}(\lambda)$$
        Cuenta eventos raros que ocurren en un **intervalo continuo** (tiempo, área, volumen) a una tasa media $\lambda$.
        $$P(X = x) = \frac{e^{-\lambda} \cdot \lambda^x}{x!}, \quad x = 0, 1, 2, \dots$$
        * **$\lambda$ (lambda):** Número promedio esperado de ocurrencias en el intervalo analizado.
        * **$x$:** Número exacto de eventos observados.
        * **$e \approx 2.71828$:** Base de los logaritmos naturales.
        * **$x!$:** Factorial del número de eventos.
        * **Media y Varianza:** $\mu = \lambda$, $\quad \sigma^2 = \lambda$.
        * *Ejemplo:* Con $\lambda = 3$ llamadas/min, $P(X=5) = \frac{e^{-3} \cdot 3^5}{5!} = \mathbf{0.1008}$.
        """)

    st.divider()

    # ==========================================================================
    # SECCIÓN 7: DISTRIBUCIONES CONTINUAS (6 MODELOS + DESGLOSE DE TÉRMINOS)
    # ==========================================================================
    st.subheader("7. Distribuciones de Probabilidad Continuas (Desglose Término a Término)")
    st.markdown(r"""
    En variables continuas la probabilidad corresponde al **área bajo la función de densidad $f(x)$**: $P(a \le X \le b) = \int_a^b f(x)\,dx$.
    """)
    st.pyplot(_dibujar_uniforme_y_exponencial())

    dc1, dc2 = st.columns(2)
    with dc1:
        st.markdown(r"""
        #### 1. Distribución Uniforme Continua $X \sim U(a, b)$
        Todos los valores del intervalo $[a, b]$ tienen igual densidad (rectángulo de altura constante):
        $$f(x) = \frac{1}{b - a} \quad (a \le x \le b) \qquad \Longrightarrow \qquad P(c \le X \le d) = \frac{d - c}{b - a}$$
        * **$a$ y $b$:** Límites mínimo y máximo posibles de la variable.
        * **$\frac{1}{b-a}$:** Altura constante de la densidad para que el área total sea $1$.
        * **$d - c$:** Longitud del subintervalo cuya probabilidad se calcula.
        * **Media y Varianza:** $\mu = \frac{a+b}{2}$, $\quad \sigma^2 = \frac{(b-a)^2}{12}$.

        #### 2. Distribución Exponencial $X \sim \text{Exp}(\lambda)$
        Mide el **tiempo de espera $x$ entre dos eventos consecutivos de Poisson**:
        $$f(x) = \lambda e^{-\lambda x} \quad (x \ge 0) \qquad \Longrightarrow \qquad P(X \le x) = 1 - e^{-\lambda x}$$
        * **$\lambda$:** Tasa promedio de ocurrencia por unidad de tiempo (misma de Poisson).
        * **$x$:** Tiempo transcurrido hasta que ocurre el siguiente evento.
        * **Media y Varianza:** $\mu = \frac{1}{\lambda}$ (tiempo medio entre llegadas), $\quad \sigma^2 = \frac{1}{\lambda^2}$.
        """)

    with dc2:
        st.markdown(r"""
        #### 3. Distribución Normal (Gaussiana) $X \sim N(\mu, \sigma^2)$
        $$f(x) = \frac{1}{\sigma \sqrt{2\pi}} e^{-\frac{1}{2}\left(\frac{x - \mu}{\sigma}\right)^2} \qquad \Longrightarrow \qquad Z = \frac{X - \mu}{\sigma}$$
        * **$\mu$:** Media poblacional (eje de simetría de la campana).
        * **$\sigma$:** Desviación estándar poblacional (determina qué tan ancha o apuntada es la curva).
        * **$Z$:** Puntaje estandarizado; mide a **cuántas desviaciones estándar** está $X$ respecto a $\mu$.

        #### 4, 5 y 6. Distribuciones Muestrales ($t$, $\chi^2$ y $F$)
        * **$t$ de Student ($gl = \nu$):** $\nu = n - 1$ son los **grados de libertad** (observaciones independientes tras estimar $\bar{x}$). Colas más anchas que $Z$.
        * **Ji-Cuadrado ($\chi^2$, $gl = \nu$):** Suma de $\nu$ variables $Z^2$ independientes; solo toma valores $\ge 0$.
        * **$F$ de Fisher-Snedecor ($gl_1, gl_2$):** Cociente $\frac{\chi^2_1 / gl_1}{\chi^2_2 / gl_2}$; compara dos varianzas (numerador $gl_1$ y denominador $gl_2$).
        """)


def _vista_ejemplo():
    st.header("Ejemplos Resueltos Paso a Paso (3 Ejemplos por Cada Tema Teórico)")
    st.markdown("Cada tema incluye **tres ejercicios resueltos**, organizados por nivel: **Básico, Intermedio y Avanzado**.")

    bloque = st.selectbox(
        "Seleccione el tema teórico para proyectar sus 3 ejemplos resueltos:",
        [
            "Tema 1: Espacio Muestral y Regla de Laplace (3 Ejemplos)",
            "Tema 2: Técnicas de Conteo — Permutaciones y Combinaciones (3 Ejemplos)",
            "Tema 3: Regla de la Adición — Unión y Diagramas de Venn (3 Ejemplos)",
            "Tema 4: Condicional, Multiplicación e Independencia (3 Ejemplos)",
            "Tema 5: Ley de Probabilidad Total y Teorema de Bayes (3 Ejemplos)",
            "Tema 6: Distribuciones Discretas — Binomial, Geométrica, Hipergeométrica y Poisson (3 Ejemplos)",
            "Tema 7: Distribuciones Continuas — Uniforme, Exponencial y Normal (3 Ejemplos)"
        ]
    )

    # ==========================================================================
    # TEMA 1: ESPACIO MUESTRAL Y LAPLACE (3 EJEMPLOS)
    # ==========================================================================
    if bloque.startswith("Tema 1"):
        st.success("**Ejemplo 1 (Básico) — Lanzamiento de Tres Monedas:**")
        st.markdown(r"""
        Se lanzan $3$ monedas legales al aire. El espacio muestral tiene $n(S) = 2^3 = 8$ resultados:
        $$S = \{CCC, CCS, CSC, SCC, CSS, SCS, SSC, SSS\}$$
        * **Pregunta:** Halle la probabilidad de obtener **exactamente dos caras ($A$)**.
        * **Solución:** Los casos favorables son $A = \{CCS, CSC, SCC\} \implies n(A) = 3$.
          $$P(A) = \frac{n(A)}{n(S)} = \frac{3}{8} = \mathbf{0.375\;(37.5\%)}$$
        """)

        st.info(r"**Ejemplo 2 (Intermedio) — Lanzamiento de Dos Dados (Suma $\le 7$):**")
        c1, c2 = st.columns([1.15, 1])
        with c1:
            st.markdown(r"""
            Se lanzan dos dados legales de $6$ caras ($n(S) = 6 \times 6 = 36$ parejas equiprobables).
            * **Pregunta:** ¿Cuál es la probabilidad de que la **suma de sus caras sea menor o igual que $7$**?
            * **Solución:** Contando en el tablero los pares $(d_1, d_2)$ con $d_1 + d_2 \le 7$:
              * Suma $2$: $1$ caso; Suma $3$: $2$ casos; Suma $4$: $3$ casos; Suma $5$: $4$ casos; Suma $6$: $5$ casos; Suma $7$: $6$ casos.
              * Total favorables: $n(A) = 1 + 2 + 3 + 4 + 5 + 6 = 21$.
              $$P(\text{Suma} \le 7) = \frac{21}{36} = \frac{7}{12} \approx \mathbf{0.5833\;(58.33\%)}$$
            """)
        with c2:
            st.pyplot(_dibujar_tablero_dos_dados())

        st.warning("**Ejemplo 3 (Avanzado) — Probabilidad Geométrica en Intervalo Continuo (Cita de Encuentro):**")
        st.markdown(r"""
        **Enunciado:** Dos compañeros acuerdan encontrarse entre las $12:00$ y las $13:00$ ($60$ minutos). Cada uno llega al azar en ese lapso y espera máximo $15$ minutos. ¿Cuál es la probabilidad de que se encuentren?
        * **Solución:** El espacio muestral $S$ es un cuadrado de $60 \times 60 = 3600\text{ min}^2$. Se encuentran si $|x - y| \le 15$. El área donde **no** se encuentran son dos triángulos rectángulos de catetos $45 \times 45$:
          $$P(\text{Encuentro}) = 1 - \frac{2 \cdot \left(\frac{45 \times 45}{2}\right)}{60 \times 60} = 1 - \frac{2025}{3600} = 1 - 0.5625 = \mathbf{0.4375\;(43.75\%)}$$
        """)

    # ==========================================================================
    # TEMA 2: TÉCNICAS DE CONTEO (3 EJEMPLOS)
    # ==========================================================================
    elif bloque.startswith("Tema 2"):
        st.success("**Ejemplo 1 (Básico) — Permutación vs. Combinación Directa:**")
        c1, c2 = st.columns(2)
        with c1:
            st.markdown(r"""
            * **Permutación (SÍ importa el orden):** En un torneo de $8$ equipos, formas de asignar Oro, Plata y Bronce:
              $$P(8, 3) = \frac{8!}{(8-3)!} = 8 \times 7 \times 6 = \mathbf{336\text{ podios}}$$
            """)
        with c2:
            st.markdown(r"""
            * **Combinación (NO importa el orden):** De los mismos $8$ equipos, elegir $3$ para representar la liga:
              $$C(8, 3) = \binom{8}{3} = \frac{8!}{3!\cdot 5!} = \mathbf{56\text{ grupos}}$$
            """)

        st.info("**Ejemplo 2 (Intermedio) — Permutación con Elementos Repetidos y Combinación con Repetición:**")
        c3, c4 = st.columns(2)
        with c3:
            st.markdown(r"""
            * **Permutación con elementos repetidos:** Señales distintas alineando $9$ banderas: $4$ rojas, $3$ azules y $2$ verdes:
              $$PR_{9}^{4,3,2} = \frac{9!}{4! \cdot 3! \cdot 2!} = \frac{362.880}{288} = \mathbf{1.260\text{ señales}}$$
            """)
        with c4:
            st.markdown(r"""
            * **Combinación con repetición:** Elegir $r = 4$ empanadas en una tienda con $n = 3$ sabores (Carne, Pollo, Queso) pudiendo repetir sabor y sin importar el orden:
              $$CR(3, 4) = \binom{3 + 4 - 1}{4} = \binom{6}{4} = \frac{6!}{4!\cdot 2!} = \mathbf{15\text{ pedidos}}$$
            """)

        st.warning("**Ejemplo 3 (Avanzado) — Conteo Compuesto con Restricción ('Al menos 2 docentes'):**")
        st.markdown(r"""
        **Enunciado:** De $6$ docentes y $5$ estudiantes ($11$ personas), se forma un comité de $4$ miembros con **al menos $2$ docentes**.
        * **Suma de casos excluyentes:**
          1. $2$ docentes y $2$ estudiantes: $\binom{6}{2}\binom{5}{2} = 15 \times 10 = 150$.
          2. $3$ docentes y $1$ estudiante: $\binom{6}{3}\binom{5}{1} = 20 \times 5 = 100$.
          3. $4$ docentes y $0$ estudiantes: $\binom{6}{4}\binom{5}{0} = 15 \times 1 = 15$.
        * **Total:** $150 + 100 + 15 = \mathbf{265\text{ comités}}$.
        """)

    # ==========================================================================
    # TEMA 3: REGLA DE LA ADICIÓN Y VENN (3 EJEMPLOS)
    # ==========================================================================
    elif bloque.startswith("Tema 3"):
        st.success("**Ejemplo 1 (Básico) — Eventos Mutuamente Excluyentes (Disjuntos):**")
        st.markdown(r"""
        En una bolsa hay $5$ fichas rojas, $3$ azules y $2$ verdes ($10$ en total). Se extrae una ficha al azar. ¿Probabilidad de que sea **roja ($R$) o verde ($V$)**?
        * Como una ficha no puede ser roja y verde a la vez ($R \cap V = \emptyset$):
          $$P(R \cup V) = P(R) + P(V) = \frac{5}{10} + \frac{2}{10} = \frac{7}{10} = \mathbf{0.70\;(70\%)}$$
        """)

        st.info("**Ejemplo 2 (Intermedio) — Eventos Compatibles (Baraja de 52 Cartas):**")
        st.markdown(r"""
        Se extrae una carta de una baraja de $52$. Probabilidad de obtener un **Rey ($K$)** o una **Pica ($\spadesuit$)**?
        * $P(K) = \frac{4}{52}$, $P(\spadesuit) = \frac{13}{52}$, y existe $1$ carta en común (Rey de Picas): $P(K \cap \spadesuit) = \frac{1}{52}$.
          $$P(K \cup \spadesuit) = \frac{4}{52} + \frac{13}{52} - \frac{1}{52} = \frac{16}{52} = \frac{4}{13} \approx \mathbf{0.3077\;(30.77\%)}$$
        """)

        st.warning(r"**Ejemplo 3 (Avanzado) — Principio de Inclusión-Exclusión para Tres Conjuntos ($A \cup B \cup C$):**")
        st.markdown(r"""
        **Enunciado:** En una encuesta a $100$ estudiantes sobre idiomas: $50$ estudian Inglés ($I$), $35$ Francés ($F$), $25$ Alemán ($A$); $15$ estudian $I \cap F$, $10$ estudian $I \cap A$, $8$ estudian $F \cap A$, y $4$ estudian los **tres idiomas** ($I \cap F \cap A$). ¿Cuál es la probabilidad de que un estudiante elegido al azar **no estudie ninguno** de los tres idiomas?
        * **Unión de 3 eventos:**
          $$P(I \cup F \cup A) = P(I)+P(F)+P(A) - P(I\cap F) - P(I\cap A) - P(F\cap A) + P(I\cap F\cap A)$$
          $$P(I \cup F \cup A) = 0.50 + 0.35 + 0.25 - 0.15 - 0.10 - 0.08 + 0.04 = \mathbf{0.81\;(81\%)}$$
        * **Complemento (Ningún idioma):** $P((I \cup F \cup A)^c) = 1 - 0.81 = \mathbf{0.19\;(19\%)}$.
        """)

    # ==========================================================================
    # TEMA 4: CONDICIONAL, MULTIPLICACIÓN E INDEPENDENCIA (3 EJEMPLOS)
    # ==========================================================================
    elif bloque.startswith("Tema 4"):
        st.success("**Ejemplo 1 (Básico) — Eventos Independientes (Lanzamiento de Moneda y Dado):**")
        st.markdown(r"""
        Se lanza una moneda y un dado simultáneamente. Probabilidad de obtener **Cara ($C$)** y un **número mayor que $4$ ($M = \{5, 6\}$)**:
        * Como los resultados no se afectan entre sí, son independientes:
          $$P(C \cap M) = P(C) \cdot P(M) = \frac{1}{2} \times \frac{2}{6} = \frac{2}{12} = \frac{1}{6} \approx \mathbf{0.1667\;(16.67\%)}$$
        """)

        st.info("**Ejemplo 2 (Intermedio) — Eventos Dependientes (Extracción Sin Reemplazo):**")
        st.markdown(r"""
        En un lote de $15$ artículos hay $12$ buenos y $3$ defectuosos. Se extraen **$2$ artículos sin devolución**. Probabilidad de que **ambos sean defectuosos**:
        * El primer evento modifica el espacio muestral del segundo:
          $$P(D_1 \cap D_2) = P(D_1) \cdot P(D_2 \mid D_1) = \frac{3}{15} \times \frac{2}{14} = \frac{6}{210} \approx \mathbf{0.0286\;(2.86\%)}$$
        """)

        st.warning("**Ejemplo 3 (Avanzado) — Confiabilidad de Sistemas en Serie y en Paralelo (3 Componentes):**")
        st.markdown(r"""
        **Enunciado:** Tres servidores independientes tienen probabilidades de funcionar sin fallos de $P(S_1)=0.90$, $P(S_2)=0.85$ y $P(S_3)=0.80$.
        * **A. Sistema en Serie (funciona solo si TODOS funcionan):**
          $$P(\text{Serie}) = P(S_1) \cdot P(S_2) \cdot P(S_3) = 0.90 \times 0.85 \times 0.80 = \mathbf{0.6120\;(61.20\%)}$$
        * **B. Sistema en Paralelo (funciona si AL MENOS UNO funciona):**
          $$P(\text{Paralelo}) = 1 - P(\text{Todos fallen}) = 1 - (0.10 \times 0.15 \times 0.20) = 1 - 0.0030 = \mathbf{0.9970\;(99.70\%)}$$
        """)

    # ==========================================================================
    # TEMA 5: PROBABILIDAD TOTAL Y TEOREMA DE BAYES (3 EJEMPLOS)
    # ==========================================================================
    elif bloque.startswith("Tema 5"):
        st.success("**Ejemplo 1 (Básico) — Diagnóstico Clínico (2 Hipótesis: Enfermo vs. Sano):**")
        st.markdown(r"""
        Prevalencia $P(E) = 0.02$, $P(S) = 0.98$. Sensibilidad $P(+ \mid E) = 0.95$, falso positivo $P(+ \mid S) = 0.04$:
        $$P(E \mid +) = \frac{(0.02)(0.95)}{(0.02)(0.95) + (0.98)(0.04)} = \frac{0.0190}{0.0582} = \mathbf{0.3265\;(32.65\%)}$$
        """)

        st.info("**Ejemplo 2 (Intermedio) — Planta de Producción con 3 Máquinas (Partición de 3 Causas):**")
        c1, c2 = st.columns([1.2, 1])
        with c1:
            st.markdown(r"""
            Tres máquinas fabrican el $50\%$ ($A$), $30\%$ ($B$) y $20\%$ ($C$) de la producción, con tasas de defecto $P(D\mid A)=0.03$, $P(D\mid B)=0.04$ y $P(D\mid C)=0.06$. Si un artículo sale defectuoso ($D$), hallar $P(C \mid D)$:
            1. $P(D) = (0.50)(0.03) + (0.30)(0.04) + (0.20)(0.06) = \mathbf{0.039}$.
            2. $P(C \mid D) = \frac{0.012}{0.039} = \mathbf{0.3077\;(30.77\%)}$.
            """)
        with c2:
            fig_b2, ax_b2 = plt.subplots(figsize=(5.2, 2.7))
            x_m = np.arange(3)
            ax_b2.bar(x_m - 0.17, [50.0, 30.0, 20.0], width=0.34, label='Previa P(M)', color='#4c78a8', edgecolor='black')
            ax_b2.bar(x_m + 0.17, [38.46, 30.77, 30.77], width=0.34, label='Posterior P(M | D)', color='#e45756', edgecolor='black')
            ax_b2.set_xticks(x_m)
            ax_b2.set_xticklabels(['Máq. A', 'Máq. B', 'Máq. C'])
            ax_b2.set_ylim(0, 62)
            ax_b2.legend(fontsize=8)
            st.pyplot(fig_b2)

        st.warning("**Ejemplo 3 (Avanzado) — Actualización Bayesiana Secuencial (Dos Pruebas Positivas Consecutivas):**")
        st.markdown(r"""
        En el **Ejemplo 1**, tras un primer positivo ($+_1$), la probabilidad subió de $2\%$ a **$P_1(E) = 0.3265$** ($P_1(S) = 0.6735$). Al aplicar una **segunda prueba independiente** que también da positiva ($+_2$):
        $$P(E \mid +_1, +_2) = \frac{(0.3265)(0.95)}{(0.3265)(0.95) + (0.6735)(0.04)} = \frac{0.3102}{0.3371} = \mathbf{0.9201\;(92.01\%)}$$
        """)

    # ==========================================================================
    # TEMA 6: DISTRIBUCIONES DISCRETAS (3 EJEMPLOS)
    # ==========================================================================
    elif bloque.startswith("Tema 6"):
        st.success("**Ejemplo 1 (Básico) — Binomial vs. Geométrica:**")
        c1, c2 = st.columns(2)
        with c1:
            st.markdown(r"""
            * **Binomial $\text{Bin}(n=6, p=0.25)$:** Un examen tiene $6$ preguntas con $4$ opciones cada una ($p=0.25$). Probabilidad de acertar **exactamente $3$** al azar:
              $$P(X = 3) = \binom{6}{3}(0.25)^3(0.75)^3 = 20(0.015625)(0.421875) = \mathbf{0.1318}$$
            """)
        with c2:
            st.markdown(r"""
            * **Geométrica $\text{Geom}(p=0.20)$:** La probabilidad de que un vendedor cierre una venta en cada visita es $p = 0.20$. Probabilidad de lograr su **primera venta en la cuarta visita ($x = 4$)**:
              $$P(X = 4) = (1 - 0.20)^{4 - 1} \cdot (0.20) = (0.80)^3(0.20) = \mathbf{0.1024}$$
              *(En promedio necesitará $\mu = \frac{1}{0.20} = 5$ visitas).*
            """)

        st.info("**Ejemplo 2 (Intermedio) — Distribución Hipergeométrica (Muestreo Sin Reemplazo):**")
        st.markdown(r"""
        **Enunciado:** Un comité de $n = 5$ personas se elige al azar de un departamento con $N = 12$ empleados, de los cuales $K = 4$ son auditores certificados. ¿Cuál es la probabilidad de que el comité incluya **exactamente $2$ auditores** y **al menos $1$ auditor**?
        * **Exactamente 2 auditores:**
          $$P(X = 2) = \frac{\binom{4}{2} \binom{8}{3}}{\binom{12}{5}} = \frac{6 \times 56}{792} = \frac{336}{792} = \mathbf{0.4242\;(42.42\%)}$$
        * **Al menos 1 auditor (por complemento):**
          $$P(X \ge 1) = 1 - P(X = 0) = 1 - \frac{\binom{4}{0}\binom{8}{5}}{\binom{12}{5}} = 1 - \frac{56}{792} = \mathbf{0.9293\;(92.93\%)}$$
        """)

        st.warning("**Ejemplo 3 (Avanzado) — Distribución de Poisson con Cambio de Escala Temporal:**")
        st.markdown(r"""
        **Enunciado:** Un centro de soporte técnico recibe en promedio **$2.5$ llamadas cada $10$ minutos**. ¿Cuál es la probabilidad de recibir **más de $2$ llamadas en un lapso de $20$ minutos**?
        1. **Ajustar $\lambda$ al nuevo intervalo de $20$ minutos:** $\lambda = 2.5 \times \frac{20}{10} = \mathbf{5.0\text{ llamadas}}$.
        2. **Aplicar complemento para $P(X > 2) = 1 - P(X \le 2)$:**
           $$P(X \le 2) = e^{-5}\left(\frac{5^0}{0!} + \frac{5^1}{1!} + \frac{5^2}{2!}\right) = 0.006738 \times (1 + 5 + 12.5) = 0.006738 \times 18.5 = 0.1247$$
           $$P(X > 2) = 1 - 0.1247 = \mathbf{0.8753\;(87.53\%)}$$
        """)

    # ==========================================================================
    # TEMA 7: DISTRIBUCIONES CONTINUAS (3 EJEMPLOS)
    # ==========================================================================
    else:
        st.success("**Ejemplo 1 (Básico) — Distribución Uniforme Continua $U(a, b)$:**")
        st.markdown(r"""
        **Enunciado:** El tiempo de descarga de un paquete de datos sigue una distribución uniforme $X \sim U(4, 16)$ segundos.
        * **Probabilidad de tardar más de $13$ segundos:**
          $$P(X > 13) = \frac{16 - 13}{16 - 4} = \frac{3}{12} = \mathbf{0.25\;(25\%)}$$
        * **Media y desviación estándar:** $\mu = \frac{4+16}{2} = \mathbf{10\text{ s}}$, $\quad \sigma = \sqrt{\frac{(16-4)^2}{12}} = \sqrt{12} \approx \mathbf{3.464\text{ s}}$.
        """)

        st.info(r"**Ejemplo 2 (Intermedio) — Distribución Exponencial $\text{Exp}(\lambda)$:**")
        st.markdown(r"""
        **Enunciado:** El tiempo de vida de un componente electrónico sigue una distribución exponencial con una **vida media de $\mu = 1.000$ horas** (por tanto, la tasa de fallo es $\lambda = \frac{1}{1000} = 0.001\text{ fallos/hora}$).
        * **Pregunta:** ¿Cuál es la probabilidad de que el componente funcione **más de $1.500$ horas**?
        * **Solución:** Usando $P(X > x) = e^{-\lambda x}$:
          $$P(X > 1500) = e^{-(0.001)(1500)} = e^{-1.5} \approx \mathbf{0.2231\;(22.31\%)}$$
        """)

        st.warning(r"**Ejemplo 3 (Avanzado) — Distribución Normal $N(\mu, \sigma^2)$: Cálculo Directo e Inverso:**")
        c1, c2 = st.columns([1.15, 1])
        with c1:
            st.markdown(r"""
            **Enunciado:** Los puntajes de admisión siguen $X \sim N(\mu = 500, \sigma = 100)$.
            1. **Cálculo directo:** Porcentaje de aspirantes con puntaje entre $450$ y $650$:
               * $Z_1 = \frac{450 - 500}{100} = -0.50 \implies P(Z \le -0.50) = 0.3085$.
               * $Z_2 = \frac{650 - 500}{100} = +1.50 \implies P(Z \le 1.50) = 0.9332$.
               * $P(450 \le X \le 650) = 0.9332 - 0.3085 = \mathbf{0.6247\;(62.47\%)}$.
            2. **Cálculo inverso (Nota de corte para el Top $5\%$):** Buscamos $Z_{0.95} = +1.645$:
               $$x_0 = 500 + (1.645)(100) = \mathbf{664.5\text{ puntos}}$$
            """)
        with c2:
            x_vals = np.linspace(150, 850, 400)
            fig_n, ax_n = plt.subplots(figsize=(5.5, 3.1))
            ax_n.plot(x_vals, stats.norm.pdf(x_vals, 500, 100), color='#1b365d', linewidth=2)
            x_fill = np.linspace(664.5, 850, 200)
            ax_n.fill_between(x_fill, stats.norm.pdf(x_fill, 500, 100), color='#e45756', alpha=0.65, label='Top 5% (x ≥ 664.5)')
            ax_n.axvline(664.5, color='#e45756', linestyle='--')
            ax_n.set_title("Percentil 95 en N(500, 100²)")
            ax_n.legend(fontsize=8)
            st.pyplot(fig_n)


def _vista_practica(df: pd.DataFrame):
    sub1, sub2, sub3 = st.tabs([
        "🧮 1. Conteo Completo, Venn y Teorema de Bayes",
        "📊 2. Distribuciones Discretas (Binomial, Geométrica, Hipergeométrica, Poisson)",
        "📈 3. Distribuciones Continuas con Áreas Sombreadas"
    ])

    # ==========================================================================
    # SUBPESTAÑA 1: CONTEO COMPLETO, VENN DINÁMICO Y BAYES
    # ==========================================================================
    with sub1:
        herramienta = st.radio(
            "Seleccione la calculadora interactiva:",
            [
                "Técnicas de Conteo (Con/Sin Orden y Con/Sin Repetición)",
                "Unión, Intersección y Diagrama de Venn Dinámico",
                "Teorema de Bayes (Diagnóstico / Clasificación)"
            ],
            horizontal=True
        )

        if herramienta == "Técnicas de Conteo (Con/Sin Orden y Con/Sin Repetición)":
            c1, c2, c3 = st.columns([1, 1, 1.3])
            n_val = c1.number_input("Opciones / Elementos (n):", min_value=1, max_value=100, value=3, step=1)
            r_val = c2.number_input("Selecciones a realizar (r):", min_value=0, max_value=100, value=4, step=1)
            rep_str = c3.text_input(
                "Para permutación con repetidos (frecuencias separadas por coma):",
                value="2, 2, 2, 2"
            )

            n_i, r_i = int(n_val), int(r_val)
            fact_n = math.factorial(n_i)
            perm_sin = math.perm(n_i, r_i) if r_i <= n_i else 0
            perm_con = n_i ** r_i
            comb_sin = math.comb(n_i, r_i) if r_i <= n_i else 0
            comb_con = math.comb(n_i + r_i - 1, r_i) if (n_i + r_i - 1) >= 0 else 0
            perm_circ = math.factorial(max(0, n_i - 1))

            m1, m2, m3 = st.columns(3)
            m1.metric("Factorial (n!)", f"{fact_n:,}" if n_i <= 20 else f"{fact_n:.4e}")
            m2.metric("Permutación sin rep. P(n, r)", f"{perm_sin:,}" if r_i <= n_i else "No aplica (r > n)")
            m3.metric("Variación con rep. (n^r)", f"{perm_con:,}" if perm_con < 10**12 else f"{perm_con:.4e}")

            m4, m5, m6 = st.columns(3)
            m4.metric("Combinación sin rep. C(n, r)", f"{comb_sin:,}" if r_i <= n_i else "No aplica (r > n)")
            m5.metric("Combinación con rep. CR(n, r)", f"{comb_con:,}" if comb_con < 10**12 else f"{comb_con:.4e}")
            m6.metric("Permutación circular (n-1)!", f"{perm_circ:,}" if n_i <= 21 else f"{perm_circ:.4e}")

            try:
                freqs = [int(x.strip()) for x in rep_str.split(',') if x.strip()]
                if freqs and all(f >= 1 for f in freqs):
                    total_letras = sum(freqs)
                    denom = math.prod(math.factorial(f) for f in freqs)
                    pr_rep = math.factorial(total_letras) // denom
                    st.info(
                        f"**Permutación con elementos repetidos** (total $N = {total_letras}$, repeticiones `{freqs}`): "
                        f"$\\frac{{{total_letras}!}}{{{' \\cdot '.join(f'{f}!' for f in freqs)}}} = \\mathbf{{{pr_rep:,}}}$ arreglos distintos."
                    )
            except ValueError:
                st.warning("Ingrese enteros positivos separados por coma para las repeticiones.")

        elif herramienta == "Unión, Intersección y Diagrama de Venn Dinámico":
            c1, c2, c3 = st.columns(3)
            pa = c1.slider("Probabilidad P(A):", 0.01, 0.99, 0.45, 0.01)
            pb = c2.slider("Probabilidad P(B):", 0.01, 0.99, 0.35, 0.01)
            relacion = c3.selectbox(
                "Tipo de relación entre A y B:",
                ["Independientes: P(A ∩ B) = P(A)·P(B)", "Mutuamente excluyentes: P(A ∩ B) = 0", "Intersección personalizada"]
            )

            if relacion.startswith("Independientes"):
                p_inter = pa * pb
            elif relacion.startswith("Mutuamente"):
                p_inter = 0.0
            else:
                max_inter = min(pa, pb)
                p_inter = st.slider("Ajuste P(A ∩ B):", 0.0, float(max_inter), float(round(max_inter / 2, 2)), 0.01)

            p_union = min(1.0, pa + pb - p_inter)
            p_a_dado_b = p_inter / pb if pb > 0 else 0.0
            p_b_dado_a = p_inter / pa if pa > 0 else 0.0
            es_indep = abs(p_inter - (pa * pb)) < 1e-6

            col_m, col_v = st.columns([1.1, 1])
            with col_m:
                r1, r2 = st.columns(2)
                r1.metric("Intersección P(A ∩ B)", f"{p_inter:.4f}")
                r2.metric("Unión P(A ∪ B)", f"{p_union:.4f}")
                r3, r4 = st.columns(2)
                r3.metric("Condicional P(A | B)", f"{p_a_dado_b:.4f}")
                r4.metric("Condicional P(B | A)", f"{p_b_dado_a:.4f}")
                if es_indep:
                    st.success("✅ **Eventos Independientes:** Se cumple que $P(A \\cap B) = P(A)\\cdot P(B)$.")
                else:
                    st.warning("⚠️ **Eventos Dependientes:** $P(A \\cap B) \\neq P(A)\\cdot P(B)$.")
            with col_v:
                st.pyplot(_dibujar_venn_dinamico(pa, pb, p_inter))

        else:
            c1, c2, c3 = st.columns(3)
            p_h = c1.slider("Probabilidad previa P(H):", 0.001, 0.990, 0.020, 0.005)
            p_e_dado_h = c2.slider("Sensibilidad P(E | H):", 0.01, 0.999, 0.950, 0.01)
            p_e_dado_no_h = c3.slider("Falso positivo P(E | Hᶜ):", 0.001, 0.990, 0.040, 0.005)

            p_no_h = 1.0 - p_h
            p_e_total = (p_h * p_e_dado_h) + (p_no_h * p_e_dado_no_h)
            p_h_dado_e = (p_h * p_e_dado_h) / p_e_total
            registrar_resultado_analisis(
                "m2_prob",
                "Actualización con el teorema de Bayes",
                {
                    "Probabilidad previa P(H)": f"{p_h:.6f}",
                    "Sensibilidad P(E|H)": f"{p_e_dado_h:.6f}",
                    "Falso positivo P(E|no H)": f"{p_e_dado_no_h:.6f}",
                    "Probabilidad total P(E)": f"{p_e_total:.6f}",
                    "Probabilidad posterior P(H|E)": f"{p_h_dado_e:.6f}"
                },
                "La probabilidad posterior combina la probabilidad previa con la verosimilitud de la evidencia; no es igual a la sensibilidad."
            )

            col_res, col_graf = st.columns([1.1, 1])
            with col_res:
                st.metric("Probabilidad Total P(E)", f"{p_e_total:.4f} ({p_e_total*100:.2f}%)")
                st.metric("Probabilidad Posterior P(H | E) — Bayes", f"{p_h_dado_e:.4f} ({p_h_dado_e*100:.2f}%)")
                st.latex(
                    rf"P(H \mid E) = \frac{{{p_h:.3f} \times {p_e_dado_h:.3f}}}{{{p_e_total:.4f}}} = \mathbf{{{p_h_dado_e:.4f}}}"
                )
            with col_graf:
                fig, ax = plt.subplots(figsize=(5.5, 3.4))
                bars = ax.bar(['Previa P(H)', 'Posterior P(H | E)'], [p_h * 100, p_h_dado_e * 100],
                              color=['#4c78a8', '#e45756'], width=0.45, edgecolor='black')
                for b in bars:
                    ax.text(b.get_x() + b.get_width()/2, b.get_height() + 1.5, f"{b.get_height():.2f}%", ha='center', fontweight='bold')
                ax.set_ylim(0, 108)
                ax.set_ylabel("Probabilidad (%)")
                ax.set_title("Actualización Bayesiana")
                ax.grid(True, linestyle='--', alpha=0.3)
                st.pyplot(fig)

    # ==========================================================================
    # SUBPESTAÑA 2: DISTRIBUCIONES DISCRETAS (5 MODELOS INTERACTIVOS)
    # ==========================================================================
    with sub2:
        dist_d = st.selectbox(
            "Seleccione la distribución discreta:",
            [
                "Binomial Bin(n, p)",
                "Geométrica Geom(p) — Primer éxito",
                "Binomial Negativa BN(r, p) — r-ésimo éxito",
                "Hipergeométrica Hiper(N, K, n) — Sin reemplazo",
                "Poisson Pois(λ)"
            ]
        )

        if dist_d == "Binomial Bin(n, p)":
            c1, c2, c3 = st.columns(3)
            n_b = c1.slider("Número de ensayos (n):", 1, 60, 12)
            p_b = c2.slider("Probabilidad de éxito (p):", 0.01, 0.99, 0.35, 0.01)
            x_b = c3.slider("Valor objetivo (x):", 0, n_b, min(4, n_b))

            xs = np.arange(0, n_b + 1)
            pmf = stats.binom.pmf(xs, n_b, p_b)
            p_exacta = stats.binom.pmf(x_b, n_b, p_b)
            p_acum_izq = stats.binom.cdf(x_b, n_b, p_b)
            p_acum_der = 1.0 - stats.binom.cdf(x_b - 1, n_b, p_b)
            registrar_resultado_analisis(
                "m2_prob",
                "Distribución binomial",
                {
                    "n": n_b,
                    "p": p_b,
                    "x": x_b,
                    "P(X=x)": f"{p_exacta:.6f}",
                    "P(X≤x)": f"{p_acum_izq:.6f}",
                    "P(X≥x)": f"{p_acum_der:.6f}"
                },
                "La binomial supone ensayos independientes, número fijo de ensayos y probabilidad de éxito constante."
            )

            m1, m2, m3, m4 = st.columns(4)
            m1.metric(f"P(X = {x_b})", f"{p_exacta:.4f}")
            m2.metric(f"P(X ≤ {x_b})", f"{p_acum_izq:.4f}")
            m3.metric(f"P(X ≥ {x_b})", f"{p_acum_der:.4f}")
            m4.metric("Media μ / Desv. σ", f"{n_b*p_b:.2f} / {math.sqrt(n_b*p_b*(1-p_b)):.2f}")

            fig, ax = plt.subplots(figsize=(9, 3.8))
            colores = ['#e45756' if val == x_b else '#4c78a8' for val in xs]
            ax.bar(xs, pmf, color=colores, edgecolor='black', alpha=0.85)
            ax.set_title(f"Distribución Binomial Bin(n={n_b}, p={p_b}) — Rojo: X = {x_b}")
            ax.set_xlabel("Número de éxitos (x)")
            ax.set_ylabel("Probabilidad P(X = x)")
            ax.grid(True, linestyle='--', alpha=0.3)
            st.pyplot(fig)

        elif dist_d == "Geométrica Geom(p) — Primer éxito":
            c1, c2 = st.columns(2)
            p_g = c1.slider("Probabilidad de éxito en cada intento (p):", 0.05, 0.95, 0.25, 0.05)
            max_x = max(15, int(math.ceil(4.5 / p_g)))
            x_g = c2.slider("Ensayo del primer éxito (x):", 1, max_x, min(3, max_x))

            xs = np.arange(1, max_x + 1)
            pmf = stats.geom.pmf(xs, p_g)
            p_ex = stats.geom.pmf(x_g, p_g)
            p_izq = stats.geom.cdf(x_g, p_g)
            p_der = 1.0 - stats.geom.cdf(x_g - 1, p_g)
            registrar_resultado_analisis(
                "m2_prob",
                "Distribución geométrica",
                {
                    "p": p_g,
                    "Primer éxito en x": x_g,
                    "P(X=x)": f"{p_ex:.6f}",
                    "P(X≤x)": f"{p_izq:.6f}",
                    "P(X≥x)": f"{p_der:.6f}"
                },
                "La distribución geométrica modela intentos independientes con probabilidad de éxito constante y cuenta el ensayo del primer éxito."
            )

            m1, m2, m3, m4 = st.columns(4)
            m1.metric(f"P(X = {x_g})", f"{p_ex:.4f}")
            m2.metric(f"P(X ≤ {x_g})", f"{p_izq:.4f}")
            m3.metric(f"P(X ≥ {x_g})", f"{p_der:.4f}")
            m4.metric("Media μ = 1/p", f"{1.0/p_g:.2f}")

            fig, ax = plt.subplots(figsize=(9, 3.8))
            colores = ['#e45756' if val == x_g else '#54a24b' for val in xs]
            ax.bar(xs, pmf, color=colores, edgecolor='black', alpha=0.85)
            ax.set_title(f"Distribución Geométrica Geom(p={p_g}) — Primer éxito en intento x = {x_g}")
            ax.set_xlabel("Número de intento (x)")
            ax.set_ylabel("Probabilidad P(X = x)")
            ax.grid(True, linestyle='--', alpha=0.3)
            st.pyplot(fig)

        elif dist_d == "Binomial Negativa BN(r, p) — r-ésimo éxito":
            c1, c2, c3 = st.columns(3)
            r_bn = c1.slider("Número de éxitos requeridos (r):", 1, 15, 3)
            p_bn = c2.slider("Probabilidad de éxito (p):", 0.10, 0.90, 0.35, 0.05)
            max_x = max(r_bn + 15, int(math.ceil(r_bn / p_bn * 2.2)))
            x_bn = c3.slider("Total de ensayos hasta el r-ésimo éxito (x):", r_bn, max_x, min(r_bn + 4, max_x))

            xs = np.arange(r_bn, max_x + 1)
            # scipy nbinom cuenta fracasos k = x - r
            pmf = stats.nbinom.pmf(xs - r_bn, r_bn, p_bn)
            p_ex = stats.nbinom.pmf(x_bn - r_bn, r_bn, p_bn)
            p_izq = stats.nbinom.cdf(x_bn - r_bn, r_bn, p_bn)
            registrar_resultado_analisis(
                "m2_prob",
                "Distribución binomial negativa",
                {
                    "Éxitos requeridos r": r_bn,
                    "p": p_bn,
                    "Ensayos hasta r éxitos": x_bn,
                    "P(X=x)": f"{p_ex:.6f}",
                    "P(X≤x)": f"{p_izq:.6f}"
                },
                "Se cuentan los ensayos necesarios para alcanzar r éxitos independientes con probabilidad de éxito constante."
            )

            m1, m2, m3 = st.columns(3)
            m1.metric(f"P(X = {x_bn})", f"{p_ex:.4f}")
            m2.metric(f"P(X ≤ {x_bn})", f"{p_izq:.4f}")
            m3.metric("Media μ = r/p", f"{r_bn/p_bn:.2f}")

            fig, ax = plt.subplots(figsize=(9, 3.8))
            colores = ['#e45756' if val == x_bn else '#f58518' for val in xs]
            ax.bar(xs, pmf, color=colores, edgecolor='black', alpha=0.85)
            ax.set_title(f"Binomial Negativa BN(r={r_bn}, p={p_bn}) — Total ensayos x = {x_bn}")
            ax.set_xlabel("Total de ensayos (x)")
            ax.set_ylabel("Probabilidad P(X = x)")
            ax.grid(True, linestyle='--', alpha=0.3)
            st.pyplot(fig)

        elif dist_d == "Hipergeométrica Hiper(N, K, n) — Sin reemplazo":
            c1, c2, c3, c4 = st.columns(4)
            N_pop = c1.number_input("Población total (N):", min_value=5, max_value=500, value=50)
            K_exitos = c2.number_input("Éxitos en población (K):", min_value=1, max_value=int(N_pop), value=min(15, int(N_pop)))
            n_muestra = c3.number_input("Tamaño muestra (n):", min_value=1, max_value=int(N_pop), value=min(10, int(N_pop)))
            max_k = min(int(K_exitos), int(n_muestra))
            min_k = max(0, int(n_muestra + K_exitos - N_pop))
            x_h = c4.slider("Éxitos en muestra (x):", min_k, max_k, min(3, max_k))

            xs = np.arange(min_k, max_k + 1)
            pmf = stats.hypergeom.pmf(xs, int(N_pop), int(K_exitos), int(n_muestra))
            p_ex = stats.hypergeom.pmf(x_h, int(N_pop), int(K_exitos), int(n_muestra))
            p_izq = stats.hypergeom.cdf(x_h, int(N_pop), int(K_exitos), int(n_muestra))
            p_der = 1.0 - stats.hypergeom.cdf(x_h - 1, int(N_pop), int(K_exitos), int(n_muestra))
            registrar_resultado_analisis(
                "m2_prob",
                "Distribución hipergeométrica",
                {
                    "Población N": int(N_pop),
                    "Éxitos en población K": int(K_exitos),
                    "Tamaño de muestra n": int(n_muestra),
                    "Éxitos en muestra x": int(x_h),
                    "P(X=x)": f"{p_ex:.6f}",
                    "P(X≤x)": f"{p_izq:.6f}",
                    "P(X≥x)": f"{p_der:.6f}"
                },
                "La distribución hipergeométrica corresponde a muestreo sin reemplazo de una población finita."
            )

            m1, m2, m3 = st.columns(3)
            m1.metric(f"P(X = {x_h})", f"{p_ex:.4f}")
            m2.metric(f"P(X ≤ {x_h})", f"{p_izq:.4f}")
            m3.metric(f"P(X ≥ {x_h})", f"{p_der:.4f}")

            fig, ax = plt.subplots(figsize=(9, 3.8))
            colores = ['#e45756' if val == x_h else '#72b7b2' for val in xs]
            ax.bar(xs, pmf, color=colores, edgecolor='black', alpha=0.85)
            ax.set_title(f"Distribución Hipergeométrica (N={int(N_pop)}, K={int(K_exitos)}, n={int(n_muestra)})")
            ax.set_xlabel("Éxitos obtenidos en la muestra (x)")
            ax.set_ylabel("Probabilidad P(X = x)")
            ax.grid(True, linestyle='--', alpha=0.3)
            st.pyplot(fig)

        else:
            c1, c2 = st.columns(2)
            lam = c1.slider("Tasa promedio (λ):", 0.5, 30.0, 4.5, 0.5)
            max_x = max(20, int(lam * 2.5))
            x_p = c2.slider("Número de eventos objetivo (x):", 0, max_x, int(round(lam)))

            xs = np.arange(0, max_x + 1)
            pmf = stats.poisson.pmf(xs, lam)
            p_exacta = stats.poisson.pmf(x_p, lam)
            p_acum_izq = stats.poisson.cdf(x_p, lam)
            p_acum_der = 1.0 - stats.poisson.cdf(x_p - 1, lam)
            registrar_resultado_analisis(
                "m2_prob",
                "Distribución de Poisson",
                {
                    "Tasa promedio λ": lam,
                    "Eventos x": x_p,
                    "P(X=x)": f"{p_exacta:.6f}",
                    "P(X≤x)": f"{p_acum_izq:.6f}",
                    "P(X≥x)": f"{p_acum_der:.6f}"
                },
                "Poisson modela conteos en un intervalo bajo una tasa media constante e independencia aproximada de los eventos."
            )

            m1, m2, m3, m4 = st.columns(4)
            m1.metric(f"P(X = {x_p})", f"{p_exacta:.4f}")
            m2.metric(f"P(X ≤ {x_p})", f"{p_acum_izq:.4f}")
            m3.metric(f"P(X ≥ {x_p})", f"{p_acum_der:.4f}")
            m4.metric("Media μ / Desv. σ", f"{lam:.2f} / {math.sqrt(lam):.2f}")

            fig, ax = plt.subplots(figsize=(9, 3.8))
            colores = ['#e45756' if val == x_p else '#2b5c8f' for val in xs]
            ax.bar(xs, pmf, color=colores, edgecolor='black', alpha=0.85)
            ax.set_title(f"Distribución de Poisson Pois(λ={lam}) — Rojo: X = {x_p}")
            ax.set_xlabel("Número de eventos (x)")
            ax.set_ylabel("Probabilidad P(X = x)")
            ax.grid(True, linestyle='--', alpha=0.3)
            st.pyplot(fig)

    # ==========================================================================
    # SUBPESTAÑA 3: DISTRIBUCIONES CONTINUAS CON ÁREAS SOMBREADAS
    # ==========================================================================
    with sub3:
        dist_c = st.selectbox(
            "Seleccione la distribución continua:",
            [
                "Uniforme Continua U(a, b)",
                "Exponencial Exp(λ)",
                "Normal N(μ, σ²)",
                "t de Student (gl)",
                "Ji-Cuadrado χ² (gl)",
                "F de Fisher-Snedecor (gl1, gl2)"
            ]
        )

        if dist_c == "Uniforme Continua U(a, b)":
            c1, c2 = st.columns(2)
            a_unif = c1.number_input("Límite inferior (a):", value=10.0, step=1.0)
            b_unif = c2.number_input("Límite superior (b):", min_value=a_unif + 0.1, value=max(30.0, a_unif + 10.0), step=1.0)
            dist_obj = stats.uniform(loc=a_unif, scale=b_unif - a_unif)
            margen = (b_unif - a_unif) * 0.15
            x_min_plot, x_max_plot = a_unif - margen, b_unif + margen
            val_defecto = (a_unif + b_unif) / 2.0

        elif dist_c == "Exponencial Exp(λ)":
            lam_exp = st.number_input("Tasa de ocurrencia (λ):", min_value=0.0001, value=0.5, step=0.1, format="%.4f")
            dist_obj = stats.expon(scale=1.0 / lam_exp)
            x_min_plot, x_max_plot = 0.0, 5.0 / lam_exp
            val_defecto = 1.0 / lam_exp
            st.info(f"Tiempo medio entre eventos: $\\mu = \\frac{{1}}{{\\lambda}} = {1.0/lam_exp:.4f}$")

        elif dist_c == "Normal N(μ, σ²)":
            cols_num = df.select_dtypes(include=[np.number]).columns.tolist() if df is not None else []
            usar_col = st.checkbox("Tomar μ y σ automáticamente de una columna de mi tabla cargada", value=False)
            if usar_col and cols_num:
                col_sel = st.selectbox("Columna numérica:", cols_num)
                s_clean = df[col_sel].dropna()
                mu = float(s_clean.mean())
                sigma = float(s_clean.std(ddof=1)) if s_clean.std(ddof=1) > 0 else 1.0
                st.info(f"Parámetros estimados de **{col_sel}**: $\\mu = {mu:.4f}$, $\\sigma = {sigma:.4f}$")
            else:
                c1, c2 = st.columns(2)
                mu = c1.number_input("Media (μ):", value=0.0, step=1.0)
                sigma = c2.number_input("Desviación estándar (σ):", min_value=0.01, value=1.0, step=0.5)
            dist_obj = stats.norm(loc=mu, scale=sigma)
            x_min_plot, x_max_plot = mu - 4 * sigma, mu + 4 * sigma
            val_defecto = mu + 1.645 * sigma

        elif dist_c == "t de Student (gl)":
            gl = st.slider("Grados de libertad (gl):", 1, 100, 15)
            dist_obj = stats.t(df=gl)
            x_min_plot, x_max_plot = -4.5, 4.5
            val_defecto = 1.75

        elif dist_c == "Ji-Cuadrado χ² (gl)":
            gl = st.slider("Grados de libertad (gl):", 1, 50, 5)
            dist_obj = stats.chi2(df=gl)
            x_min_plot, x_max_plot = 0.0, max(20.0, gl + 4 * math.sqrt(2 * gl))
            val_defecto = float(dist_obj.ppf(0.95))

        else:
            c1, c2 = st.columns(2)
            gl1 = c1.slider("Grados de libertad numerador (gl1):", 1, 30, 4)
            gl2 = c2.slider("Grados de libertad denominador (gl2):", 2, 500, 40)
            dist_obj = stats.f(dfn=gl1, dfd=gl2)
            x_min_plot, x_max_plot = 0.0, max(6.0, float(dist_obj.ppf(0.995)) * 1.2)
            val_defecto = float(dist_obj.ppf(0.95))

        modo_calc = st.radio(
            "¿Qué desea calcular?",
            [
                "Calcular Probabilidad (Área sombreada) dado un valor X",
                "Hallar Valor Crítico de Tabla dado un nivel α (ej. α = 0.05)"
            ],
            horizontal=True
        )

        x_grid = np.linspace(x_min_plot, x_max_plot, 600)
        y_grid = dist_obj.pdf(x_grid)

        fig, ax = plt.subplots(figsize=(9.5, 4.2))
        ax.plot(x_grid, y_grid, color='#1b365d', linewidth=2.2, label='Densidad f(x)')

        if modo_calc == "Calcular Probabilidad (Área sombreada) dado un valor X":
            c_tipo, c_val = st.columns([1.3, 1])
            tipo_area = c_tipo.selectbox(
                "Región a sombrear:",
                [
                    "Cola izquierda: P(X ≤ x)",
                    "Cola derecha: P(X ≥ x)",
                    "Intervalo central: P(a ≤ X ≤ b)"
                ]
            )

            if tipo_area == "Cola izquierda: P(X ≤ x)":
                x_cut = c_val.number_input("Valor de corte (x):", value=float(round(val_defecto, 4)))
                prob = float(dist_obj.cdf(x_cut))
                xf = x_grid[x_grid <= x_cut]
                ax.fill_between(xf, dist_obj.pdf(xf), color='#e45756', alpha=0.55, label=f'Área P(X ≤ {x_cut:.3f}) = {prob:.4f}')
                ax.axvline(x_cut, color='#e45756', linestyle='--')
                st.success(f"**Probabilidad acumulada izquierda:** $P(X \\le {x_cut:.4f}) = \\mathbf{{{prob:.4f}}}$ ($\\mathbf{{{prob*100:.2f}\\%}}$)")

            elif tipo_area == "Cola derecha: P(X ≥ x)":
                x_cut = c_val.number_input("Valor de corte (x):", value=float(round(val_defecto, 4)))
                prob = float(1.0 - dist_obj.cdf(x_cut))
                xf = x_grid[x_grid >= x_cut]
                ax.fill_between(xf, dist_obj.pdf(xf), color='#e45756', alpha=0.55, label=f'Área P(X ≥ {x_cut:.3f}) = {prob:.4f}')
                ax.axvline(x_cut, color='#e45756', linestyle='--')
                st.success(f"**Probabilidad de cola derecha:** $P(X \\ge {x_cut:.4f}) = \\mathbf{{{prob:.4f}}}$ ($\\mathbf{{{prob*100:.2f}\\%}}$)")

            else:
                ca, cb = st.columns(2)
                a_cut = ca.number_input("Límite inferior (a):", value=float(round(dist_obj.ppf(0.20), 4)))
                b_cut = cb.number_input("Límite superior (b):", value=float(round(dist_obj.ppf(0.80), 4)))
                prob = float(dist_obj.cdf(b_cut) - dist_obj.cdf(a_cut))
                xf = x_grid[(x_grid >= a_cut) & (x_grid <= b_cut)]
                ax.fill_between(xf, dist_obj.pdf(xf), color='#2ca02c', alpha=0.5, label=f'Área P({a_cut:.2f} ≤ X ≤ {b_cut:.2f}) = {prob:.4f}')
                ax.axvline(a_cut, color='#2ca02c', linestyle='--')
                ax.axvline(b_cut, color='#2ca02c', linestyle='--')
                st.success(f"**Probabilidad en el intervalo:** $P({a_cut:.4f} \\le X \\le {b_cut:.4f}) = \\mathbf{{{prob:.4f}}}$ ($\\mathbf{{{prob*100:.2f}\\%}}$)")

            registrar_resultado_analisis(
                "m2_prob",
                f"Área de probabilidad: {dist_c}",
                {
                    "Distribución": dist_c,
                    "Región": tipo_area,
                    "Probabilidad": f"{prob:.6f}",
                    "Porcentaje": f"{prob * 100:.3f}%"
                },
                "En una variable continua, la probabilidad de una región corresponde al área bajo la densidad en ese intervalo."
            )

        else:
            c_alfa, c_colas = st.columns(2)
            alfa = c_alfa.selectbox("Nivel de significancia (α):", [0.10, 0.05, 0.025, 0.01, 0.005], index=1)
            colas = c_colas.selectbox(
                "Tipo de región crítica:",
                ["Cola derecha (α)", "Cola izquierda (α)", "Dos colas (α/2 a cada lado)"]
            )

            if colas == "Cola derecha (α)":
                vc = float(dist_obj.ppf(1.0 - alfa))
                xf = x_grid[x_grid >= vc]
                ax.fill_between(xf, dist_obj.pdf(xf), color='#d62728', alpha=0.6, label=f'Zona rechazo α = {alfa} (Crítico = {vc:.4f})')
                ax.axvline(vc, color='#d62728', linestyle='--')
                st.info(f"**Valor Crítico (cola derecha, α = {alfa}):** $\\mathbf{{{vc:.4f}}}$")

            elif colas == "Cola izquierda (α)":
                vc = float(dist_obj.ppf(alfa))
                xf = x_grid[x_grid <= vc]
                ax.fill_between(xf, dist_obj.pdf(xf), color='#d62728', alpha=0.6, label=f'Zona rechazo α = {alfa} (Crítico = {vc:.4f})')
                ax.axvline(vc, color='#d62728', linestyle='--')
                st.info(f"**Valor Crítico (cola izquierda, α = {alfa}):** $\\mathbf{{{vc:.4f}}}$")

            else:
                vc_izq = float(dist_obj.ppf(alfa / 2.0))
                vc_der = float(dist_obj.ppf(1.0 - alfa / 2.0))
                xf1 = x_grid[x_grid <= vc_izq]
                xf2 = x_grid[x_grid >= vc_der]
                ax.fill_between(xf1, dist_obj.pdf(xf1), color='#d62728', alpha=0.6, label=f'Colas α/2 = {alfa/2} ({vc_izq:.3f} y {vc_der:.3f})')
                ax.fill_between(xf2, dist_obj.pdf(xf2), color='#d62728', alpha=0.6)
                ax.axvline(vc_izq, color='#d62728', linestyle='--')
                ax.axvline(vc_der, color='#d62728', linestyle='--')
                st.info(f"**Valores Críticos bilaterales (α = {alfa}):** Inferior = $\\mathbf{{{vc_izq:.4f}}}$ | Superior = $\\mathbf{{{vc_der:.4f}}}$")

            valores_criticos = (
                f"[{vc_izq:.6g}, {vc_der:.6g}]"
                if colas.startswith("Dos colas")
                else f"{vc:.6g}"
            )
            registrar_resultado_analisis(
                "m2_prob",
                f"Valor crítico: {dist_c}",
                {
                    "Distribución": dist_c,
                    "Región crítica": colas,
                    "Alfa": alfa,
                    "Valor crítico": valores_criticos
                },
                "El valor crítico depende de la distribución, sus grados de libertad y si la región de rechazo es unilateral o bilateral."
            )

        ax.set_title(f"Curva de Densidad y Área Sombreada — {dist_c}")
        ax.set_xlabel("Valor de la variable / estadístico")
        ax.set_ylabel("Densidad f(x)")
        ax.legend()
        ax.grid(True, linestyle='--', alpha=0.3)
        plt.tight_layout()
        st.pyplot(fig)


def mostrar_modulo_probabilidad(df: pd.DataFrame):
    st.title("🎲 Módulo 2: Probabilidad, Teorema de Bayes y Distribuciones")
    renderizar_flujo_pedagogico(
        clave_modulo="m2_prob",
        funcion_teoria=_vista_teoria,
        funcion_ejemplo=_vista_ejemplo,
        funcion_practica=_vista_practica,
        df=df,
        objetivos=[
            "Diferenciar probabilidad clásica, frecuencial y subjetiva.",
            "Calcular probabilidades conjuntas, marginales y condicionales.",
            "Aplicar independencia, Bayes y distribuciones conocidas.",
            "Interpretar probabilidades dentro de un contexto concreto."
        ],
        errores_comunes=[
            "Tratar eventos dependientes como independientes.",
            "Invertir P(A|B) y P(B|A).",
            "Omitir las probabilidades previas al aplicar Bayes.",
            "Confundir un valor extremo esperado con un evento imposible."
        ]
    )