# -*- coding: utf-8 -*-
"""
Created on Mon Nov  2 15:46:08 2026

@author: Admin
"""

# 0. 실행 방법

# 상단에 Run > configuration per file > Runner를 external terminal로 변경
# following directory 선택 후 폴더를 현 작업 폴더로 설정

import streamlit as st
import sys
import pandas as pd
from streamlit.web import cli as stcli
from project2_modified import load_data, anova_pro, wafer_map, fdc_trend, \
    cpk_pro, OLS_pro, OLS_selection, make_coef_df, recipe_comb_pro, corr_heatmap, regression_app
import matplotlib.pyplot as plt

import matplotlib.font_manager as fm
import os
import platform

# OS별 한글 폰트 자동 설정
system_name = platform.system()

if system_name == 'Windows':
    plt.rc('font', family='Malgun Gothic')
elif system_name == 'Darwin':  # macOS
    plt.rc('font', family='AppleGothic')
else:  # Linux (Streamlit Cloud 등)
    font_path = "/usr/share/fonts/truetype/nanum/NanumGothic.ttf"
    if os.path.exists(font_path):
        fm.fontManager.addfont(font_path)
    font_name = fm.FontProperties(fname=font_path).get_name()
    plt.rcParams["font.family"] = font_name
    plt.rc('font', family='NanumGothic')

# 마이너스 기호 깨짐 방지
plt.rcParams['axes.unicode_minus'] = False

st.set_page_config(page_title='letuin', layout='wide')

@st.cache_data
def get_all_dataset():
    
    with st.spinner('데이터 세트를 구성 중입니다...'):
        
        df_pecvd, df_waf, df_recipe = load_data()    
        print('ok')
    
    return df_pecvd, df_waf, df_recipe


df_pecvd, df_waf, df_recipe=get_all_dataset()

st.set_page_config(page_title = 'letuin', layout = 'wide')

def main():
    menus = ["1. EDA (데이터 탐색)", "2. Wafer 좌표", "3. Wafer THK Heatmap", \
             "4. ANOVA", "5. Cpk", "6. 상관계수", "7. 최소제곱법:OLS", "8. FDC Trend", "9. 선택 다중회귀"]
    menu = st.sidebar.radio("렛유인", menus)

#%%

    # 1.EDA 데이터 탐색
    if menu == menus[0]:
        st.markdown(menu)
        st.dataframe(df_pecvd)
        st.dataframe(df_waf)
        st.dataframe(df_recipe)
        
        st.subheader("Recipe 조합")
        
        df_rep_comb, df_diff = recipe_comb_pro(df_recipe)
        
        st.write("고유 Recipe 조합")
        st.dataframe(df_rep_comb, use_container_width=True)
        
        st.subheader("6개 변수가 동일하고 1개 변수만 다른 조합")
        
        if not df_diff.empty:
        
            for col in df_diff['Different Variable'].unique():
        
                st.markdown(f"**{col}만 다른 조합**")
        
                df_group = df_diff[df_diff['Different Variable'] == col]
        
                st.dataframe(
                    df_group.drop(columns='Different Variable'),
                    use_container_width=True,
                    hide_index=True
                )
        
        else:
            st.write("해당하는 조합이 없습니다.")
    
#%%
    
    # 2. Wafer 좌표
    elif menu == menus[1]:
        st.subheader("2. Wafer 좌표")      
        st.image("Wafer_coord.png", use_container_width=True)
    
    
    
    
    # 3. Wafer THK Heatmap
    elif menu == menus[2]:

        st.markdown(menu)
        
        wafer_cols = list(df_waf.columns[3:])
        
        # 1. 분석 조건 설정
        with st.form("wafer_map_form"):
        
            # Wafer 다중 선택
            selected_wafers = st.multiselect(
                "Wafer 선택",
                options=wafer_cols,
                default=wafer_cols
            )
        
            # WIW / WTW 선택
            mode = st.radio(
                "Analysis Mode",
                ["WIW", "WTW"],
                horizontal=True
            )
        
            # Heatmap 그리기 버튼
            submitted = st.form_submit_button(
                "Heatmap 그리기"
            )
        
        # 2. 버튼 클릭 시 Heatmap 생성
        if submitted:
        
            if len(selected_wafers) == 0:
                st.warning("Wafer를 하나 이상 선택해주세요.")
        
            else:
                fig = wafer_map(
                    df_waf,
                    selected_wafers,
                    mode=mode
                )
        
                st.pyplot(fig, use_container_width=True)
        
                plt.close(fig)
    
#%%
    
    # 4. ANOVA
    elif menu == menus[3]:
        st.markdown(menu)
        
        wafer_cols = list(df_waf.columns[3:])
        
        wafer_idx = st.selectbox(
            "Wafer 번호 선택",
            range(len(wafer_cols)),
            format_func=lambda i: "Prerun" if i == len(wafer_cols)-1 else f"Wafer {i+1}"
        )

        selected_col = wafer_cols[wafer_idx]
        
        st.dataframe(anova_pro(df_waf, selected_col))
    
#%%
    
    # 5. Cpk
    elif menu == menus[4]:

        st.markdown(menu)
        
        li_rep = [x for x in df_recipe.columns if 'rep' in x]
        
        diff_dict = {}
        
        for col in li_rep:
            diff_dict[col] = st.slider(
                f"{col} Tolerance 설정",
                min_value=0.01,
                max_value=0.10,
                value=0.05,
                step=0.01,
                key=f"tol_{col}"
            )
        
        st.dataframe(cpk_pro(df_recipe, diff_dict))

#%%

    # 6. 상관계수
    elif menu == menus[5]:
        st.markdown(menu)
        
        var_type = ['recipe', 'flow']
        var_sel = st.radio("변수 타입을 선택하세요.: ",
                            var_type, horizontal= True)
        if var_sel == 'recipe':
            var_sel = 'rep'
        
        fig = corr_heatmap(df_recipe, var_sel)
        st.pyplot(fig)
        
#%%
    
    # 7. OLS
    elif menu == menus[6]:
        
        st.markdown(menu)
        
        # 1. Target 선택
        sel_target = ['waf_cmean', 'waf_mean', 'waf_uniformity']
        
        chk_target = st.radio(
            "target을 선택하세요:",
            sel_target,
            horizontal=True
        )
        
        # 2. Recipe / Flow 선택
        chk_run = st.radio(
            "recipe와 flow를 선택하세요:",
            ['recipe', 'flow'],
            horizontal=True,
            index=0
        )
        
        # 3. 변수 선택 방식
        chk_method = st.radio(
            "변수 선택 방법:",
            ['선택 안 함', '전진 선택법', '후진 제거법'],
            horizontal=True
        )
        
        # 4. 분석에 사용할 열 선택
        cols_recipe = df_recipe.columns[1:7].tolist() + [chk_target]
        cols_flow = df_recipe.columns[7:13].tolist() + [chk_target]
        
        if chk_run == 'recipe':
            cols = cols_recipe
        else:
            cols = cols_flow
        
        cols = ['WaferNo'] + cols
        
        # 5. 전체 변수 기준 기본 회귀분석
        summary, df_result, coef_df, vif_data = OLS_pro(
            df_recipe[cols],
            chk_target
        )
        
        # --------------------------------
        # 6. df_result와 VIF 먼저 출력
        # --------------------------------
        
        st.subheader("실제값 vs 예측값")
        st.dataframe(df_result, use_container_width=True)
        
        st.subheader("VIF 다중공선성 분석")
        st.dataframe(vif_data, use_container_width=True)
        
        # --------------------------------
        # 7. 변수 선택 방식에 따른 분석
        # --------------------------------
        
        if chk_method == '선택 안 함':
        
            st.subheader("회귀분석 결과")
            st.write(summary)
        
            st.subheader("회귀계수 및 통계량")
            st.dataframe(coef_df, use_container_width=True)
        
        
        else:
        
            # 선택 방식 지정
            if chk_method == '전진 선택법':
                method = 'forward'
            else:
                method = 'backward'
        
            # 변수 선택 수행
            history = OLS_selection(
                df_recipe[cols],
                chk_target,
                method
            )
        
            # 단계별 결정계수 데이터 생성
            chart_data = pd.DataFrame({
                '단계': [item['label'] for item in history],
                '결정계수': [item['r2'] for item in history]
            })
        
            # 결정계수 그래프
            st.subheader(f"{chk_method} - 단계별 결정계수")
        
            st.line_chart(
                chart_data.set_index('단계'),
                y='결정계수'
            )
        
            # 사용자가 확인할 단계 선택
            selected_label = st.selectbox(
                "확인할 회귀모델 단계를 선택하세요:",
                [item['label'] for item in history]
            )
        
            # 선택한 단계의 모델 결과 가져오기
            selected_model = next(
                item for item in history
                if item['label'] == selected_label
            )
        
            selected_results = selected_model['results']
        
            # 선택된 변수 확인
            st.write("선택된 독립변수:", selected_model['variables'])
            st.write("결정계수 R²:", round(selected_model['r2'], 5))
        
            # 선택된 모델의 회귀분석 결과
            st.subheader("선택된 모델의 회귀분석 결과")
            st.write(selected_results.summary())
        
            # 회귀계수 및 통계량
            selected_coef_df = make_coef_df(selected_results)
        
            st.subheader("회귀계수 및 통계량")
            st.dataframe(selected_coef_df, use_container_width=True)
        
#%%
    
    # 8. FDC Trend
    elif menu == menus[7]:

        st.markdown(menu)

        # Wafer 번호 선택
        wafer_list = df_recipe.iloc[:, 0].dropna().unique().tolist()

        wafer_no = st.selectbox(
            "Wafer 번호 선택",
            wafer_list
        )

        # 선택한 Wafer의 FDC Trend 그래프
        fig = fdc_trend(df_recipe, wafer_no)

        st.pyplot(fig, use_container_width=True)
        
    
    # 9. 데이터 전처리 후 회귀분석
    elif menu == menus[8]:
        
        st.markdown(menu)
        regression_app()

#%%


if __name__ == "__main__": #if 전체 실행(F5)을 하면
    if st.runtime.exists():
        main()
    
    else:
        sys.argv = ['streamlit', 'run', sys.argv[0]]
        sys.exit(stcli.main())

#%%

        
