import numpy as np
import pandas as pd
import pyomo.environ as pyo
from copy import copy

# --- General simulation / solver settings ------------------------------------
TIME_HORIZON = 24
REFERENCE_BUS_COUNT = 1
SOLVER_NAME = 'gurobi'
SOLVER_MIP_GAP = 1e-4
MAX_ITERATIONS = 20
OPTIMALITY_TOLERANCE = 1e-4
NUMERICAL_ZERO_TOL = 1e-12

# --- Unit/base conversion -----------------------------------------------------
EC_POWER_BASE = 0.01
MV_POWER_BASE = 100.0
MW_TO_KW = 1000.0

# --- Battery ------------------------------------------------------------------
BATTERY_EFFICIENCY = 0.95
SOC_MIN = 0.10
SOC_MAX = 0.90
SOC_INITIAL = 0.50
SOC_FINAL = 0.50

# --- Common operating costs / numerical regularization -----------------------
PV_COST = 0.01
DISCHARGE_COST = 0.01
EPSILON_LOSS = 1e-5
BIG_M = 10

# --- MV network / EC placement ------------------------------------------------
ALL_EC_MV_BUS = {'EC1': 7, 'EC2': 32, 'EC3': 23, 'EC4': 14}
import os
from pathlib import Path
_selected = os.environ.get('EC_ACTIVE', 'EC1,EC2,EC3,EC4').split(',')
EC_IDS = tuple(e.strip() for e in _selected if e.strip())
if not EC_IDS or len(set(EC_IDS)) != len(EC_IDS) or any(e not in ALL_EC_MV_BUS for e in EC_IDS):
    raise ValueError(f'Invalid EC_ACTIVE: {EC_IDS}')
EC_MV_BUS = {e: ALL_EC_MV_BUS[e] for e in EC_IDS}


# --- Flexibility: MV and EC ---------------------------------------------------
MV_FLEX_NEG_MAX_FRACTION = 0.10         
EC_FLEX_NEG_MAX_FRACTION = 0.20         
MV_FLEX_COST = 70                       
EC_MV_FLEX_COST = 30.0                  
EC_ACTIVATION_COST = 0.005              
EC_FLEX_PAYMENT_WEIGHT = 0.10           

# Endogenous EC flexibility cost C_Flex(i,t)
EC_FLEX_COST_MAX = 60                   
EC_FLEX_COST_MIN = 10                   

# --- Flexibility price bounds -------------------------------------------------
LAMBDA_FLEX_UB_SG_FACTOR = 1.1
LAMBDA_FLEX_LB_SG_FACTOR = 0.5

# --- Piecewise McCormick ------------------------------------------------------
MCCORMICK_LAMBDA_SEGMENTS = 6

# --- Network congestion / corrective actions ---------------------------------
MV_STAGE2_BASE_LINE_LOADING = 0.75
HPR_BASE_LINE_LOADING = 0.8 
LINE_CAPACITY_FLEX_MAX_FRACTION = 0.20  
CORRECTIVE_ACTION_PENALTY = 500         

# --- Stage 4: internal market -------------------------------------------------
INTERNAL_MARKET_ALPHA_BETA = 0.50

# --- Input files ---------------------------------------------------------------
DATA_DIR = Path(__file__).resolve().parent
MV_CASE_STUDY_FILE = str(DATA_DIR / 'MV_Input_33_MW_units.xlsx')
ALL_EC_FILES = {
    'EC1': str(DATA_DIR / 'EC1_LVDN.xlsx'),
    'EC2': str(DATA_DIR / 'EC2_LVDN.xlsx'),
    'EC3': str(DATA_DIR / 'CIGRE_EC3.xlsx'),
    'EC4': str(DATA_DIR / 'CIGRE_EC4.xlsx'),
}
EC_FILES = {e: ALL_EC_FILES[e] for e in EC_IDS}


class EnergyCommunity:
    def __init__(self, name=None):
        self.Time = TIME_HORIZON
        self.refB = REFERENCE_BUS_COUNT
        self.Fi = BATTERY_EFFICIENCY
        self.SOC_min = SOC_MIN
        self.SOC_max = SOC_MAX

    def ReadExcelFile(self, EC_File):
        self.Buses = pd.read_excel(EC_File, sheet_name='Buses')
        self.Links = pd.read_excel(EC_File, sheet_name='Adj_Matrix')
        self.Lines = pd.read_excel(EC_File, sheet_name='Lines')
        self.DemandProfiles = pd.read_excel(EC_File, sheet_name='Demand').drop(columns=['Hour'], errors='ignore').reset_index(drop=True)
        self.PVProfiles = pd.read_excel(EC_File, sheet_name='PV').drop(columns=['Hour'], errors='ignore').reset_index(drop=True)
        self.PriceProfiles = pd.read_excel(EC_File, sheet_name='Price').drop(columns=['Hour'], errors='ignore').reset_index(drop=True)

        self.Agents = self.Buses.loc[self.Buses['PL'] > 0, 'bus_i'].astype(int).tolist()
        self.buses = len(self.Buses)
        self.x = pd.DataFrame(np.zeros([self.buses,self.buses]))
        self.r = pd.DataFrame(np.zeros([self.buses,self.buses]))
        self.Smax = pd.DataFrame(np.zeros([self.buses,self.buses]))

        for k in range(len(self.Lines)):
            i, j = int(self.Lines.loc[k,'fbus']), int(self.Lines.loc[k,'tbus'])
            self.x.loc[i-1,j-1] = self.x.loc[j-1,i-1] = self.Lines.loc[k,'x']
            self.r.loc[i-1,j-1] = self.r.loc[j-1,i-1] = self.Lines.loc[k,'r']
            self.Smax.loc[i-1,j-1] = self.Smax.loc[j-1,i-1] = self.Lines.loc[k,'Smax']

    def Model(self):
        model = pyo.ConcreteModel()

        ## SETS ##
        model.B = pyo.Set(initialize=np.arange(1,self.buses+1))
        model.A = pyo.Set(initialize=self.Agents)
        model.refB = pyo.Set(initialize=np.arange(1,self.refB+1))
        model.T = pyo.Set(initialize=np.arange(1,self.Time+1))

        def Set_L_init(model):
            return ((i+1,j+1) for i in np.arange(0,self.buses) for j in np.arange(0,self.buses) if self.Links.loc[i,j]==1 if i<j)
        model.L = pyo.Set(dimen=2,initialize=Set_L_init)

        ## PARAMETERS ##
        def PL_Max_init(model,i):
            return self.Buses.loc[i-1,'PL']
        model.PL_Max = pyo.Param(model.A,rule=PL_Max_init)

        def PL_init(model,i,t):
            col = 'P_'+str(i)
            if col in self.DemandProfiles.columns:
                return self.Buses.loc[i-1,'PL']*self.DemandProfiles.loc[t-1,col]
            else:
                return 0
        model.PL = pyo.Param(model.A,model.T,rule=PL_init)

        def QL_init(model,i,t):
            col = 'P_'+str(i)
            if col in self.DemandProfiles.columns:
                return self.Buses.loc[i-1,'QL']*self.DemandProfiles.loc[t-1,col]
            else:
                return 0
        model.QL = pyo.Param(model.B,model.T,rule=QL_init)

        def DG_init(model,i):
            return self.Buses.loc[i-1,'DG']
        model.DG = pyo.Param(model.A,rule=DG_init)

        def BT_init(model,i):
            return self.Buses.loc[i-1,'BT']
        model.BT = pyo.Param(model.A,rule=BT_init)

        def E_BT_init(model,i):
            return self.Buses.loc[i-1,'E_BT']
        model.E_BT = pyo.Param(model.A,rule=E_BT_init)

        def PGmax_init(model,i,t):
            return self.PVProfiles.loc[t-1,'PG_max']
        model.PG_max = pyo.Param(model.A,model.T,rule=PGmax_init)

        def x_init(model,i,j):
            return self.x.loc[i-1,j-1]
        model.X = pyo.Param(model.B,model.B,rule=x_init)

        def r_init(model,i,j):
            return self.r.loc[i-1,j-1]
        model.R = pyo.Param(model.B,model.B,rule=r_init)

        def Price_init(model,t):
            return self.PriceProfiles.loc[t-1,'Price']
        model.Lambda_BG = pyo.Param(model.T,rule=Price_init)

        def Price_SG_init(model,t):
            return self.PriceProfiles.loc[t-1,'Price_SG']
        model.Lambda_SG = pyo.Param(model.T,rule=Price_SG_init)

        def Smax_init(model,i,j):
            return self.Smax.loc[i-1,j-1]
        model.s_max = pyo.Param(model.B,model.B,rule=Smax_init)

        def P_SG_max_init(model,i):
            return self.Buses.loc[i-1,'P_SG_max']
        model.P_SG_max = pyo.Param(model.B,rule=P_SG_max_init)

        def P_BG_max_init(model,i):
            return self.Buses.loc[i-1,'P_BG_max']
        model.P_BG_max = pyo.Param(model.B,rule=P_BG_max_init)

        def Vmax_init(model,i):
            return self.Buses.loc[i-1,'Vmax']
        model.Vmax = pyo.Param(model.B,rule=Vmax_init)

        def Vmin_init(model,i):
            return self.Buses.loc[i-1,'Vmin']
        model.Vmin = pyo.Param(model.B,rule=Vmin_init)

        def P_BT_max_init(model,i):
            return self.Buses.loc[i-1,'P_BT_max']
        model.P_BT_max = pyo.Param(model.A,rule=P_BT_max_init)

        ## CONSTANTS ##
        model.Fi = self.Fi
        model.SOC_min = self.SOC_min
        model.SOC_max = self.SOC_max
        model.sb = EC_POWER_BASE
        model.C_PV = PV_COST
        model.C_DS = DISCHARGE_COST
        model.SOC_init = SOC_INITIAL
        model.SOC_end = SOC_FINAL
        model.epsilon_loss = EPSILON_LOSS

        ## VARIABLES ##
        model.pg = pyo.Var(model.A,model.T,within=pyo.NonNegativeReals,initialize=0)
        model.vs = pyo.Var(model.B,model.T,initialize=0)
        model.p = pyo.Var(model.L,model.T)
        model.q = pyo.Var(model.L,model.T)
        model.l = pyo.Var(model.L,model.T,within=pyo.NonNegativeReals,initialize=0)
        model.q_bg = pyo.Var(model.B,model.T,within=pyo.Reals,initialize=0)
        model.soc = pyo.Var(model.A,model.T,within=pyo.NonNegativeReals,initialize=0)
        model.ch = pyo.Var(model.A,model.T,within=pyo.NonNegativeReals,initialize=0)
        model.ds = pyo.Var(model.A,model.T,within=pyo.NonNegativeReals,initialize=0)
        model.w = pyo.Var(model.A,model.T,within=pyo.Binary,initialize=0)
        model.kappa_bg = pyo.Var(model.B,model.T,within=pyo.NonNegativeReals,initialize=0)
        model.kappa_sg = pyo.Var(model.B,model.T,within=pyo.NonNegativeReals,initialize=0)
        model.dp = pyo.Var(model.A,model.T,within=pyo.Reals,initialize=0)
        model.loss_alloc = pyo.Var(model.A,model.T,within=pyo.NonNegativeReals,initialize=0)

        ## OBJECTIVE FUNCTION ##
        def Fun_obj(model):
            return sum(model.Lambda_BG[t]*(model.kappa_bg[i,t]*model.sb) - model.Lambda_SG[t]*(model.kappa_sg[i,t]*model.sb) for i in model.B for t in model.T) + sum(model.pg[i,t]*model.sb*model.C_PV + model.ds[i,t]*model.sb*model.C_DS for i in model.A for t in model.T) + model.epsilon_loss*sum(model.R[i,j]*model.l[i,j,t] for (i,j) in model.L for t in model.T)
        model.FunObj = pyo.Objective(rule=Fun_obj,sense=pyo.minimize)

        ## CONSTRAINTS ##
        ## Power Flow --------------------------------------------->
        def NPFE_P(model,i,t):
            value1 = sum(model.p[m,n,t] for (m,n) in model.L if m==i) - sum(model.p[n,m,t] - model.R[n,m]*model.l[n,m,t] for (n,m) in model.L if m==i)
            if i in model.A:
                return value1 == model.dp[i,t]
            else:
                return value1 == model.kappa_bg[i,t] - model.kappa_sg[i,t]
        model.npfe_p = pyo.Constraint(model.B,model.T,rule=NPFE_P)

        def NPFE_Q(model,i,t):
            value2 = sum(model.q[m,n,t] for (m,n) in model.L if m==i) - sum(model.q[n,m,t] - model.X[n,m]*model.l[n,m,t] for (n,m) in model.L if m==i)
            return value2 == model.q_bg[i,t] - (model.QL[i,t]/model.sb)
        model.npfe_q = pyo.Constraint(model.B,model.T,rule=NPFE_Q)

        def Gamma_R(model,i,t):
            return model.pg[i,t] - (model.PL[i,t]/model.sb) + model.ds[i,t] - model.ch[i,t] == model.dp[i,t]
        model.gamma_r = pyo.Constraint(model.A,model.T,rule=Gamma_R)

        def Loss_Allocation(model,t):
            return sum(model.loss_alloc[i,t] for i in model.A) == sum(model.R[i,j]*model.l[i,j,t] for (i,j) in model.L)
        model.loss_allocation = pyo.Constraint(model.T,rule=Loss_Allocation)

        def LPFE_R(model,i,j,t):
            return model.vs[j,t] == model.vs[i,t] - 2*(model.R[i,j]*model.p[i,j,t] + model.X[i,j]*model.q[i,j,t]) + (model.R[i,j]**2 + model.X[i,j]**2)*model.l[i,j,t]
        model.lpfe_r = pyo.Constraint(model.L,model.T,rule=LPFE_R)

        def LPFE_Iq(model,i,j,t):
            return (model.p[i,j,t]**2 + model.q[i,j,t]**2) <= model.l[i,j,t]*model.vs[i,t]
        model.lpfe_iq = pyo.Constraint(model.L,model.T,rule=LPFE_Iq)

        def LPFE_Iq2(model,i,j,t):
            return (model.p[i,j,t]**2 + model.q[i,j,t]**2) <= (model.s_max[i,j]/model.sb)**2
        model.lpfe_iq2 = pyo.Constraint(model.L,model.T,rule=LPFE_Iq2)

        def Cap_Limit(model,i,t):
            return pyo.inequality(0,model.pg[i,t],(model.DG[i]/model.sb)*model.PG_max[i,t])
        model.cap_limit = pyo.Constraint(model.A,model.T,rule=Cap_Limit)

        def P_SG_Const(model,i,t):
            return model.kappa_sg[i,t] <= (model.P_SG_max[i]/model.sb)
        model.kappa_sg_const = pyo.Constraint(model.B,model.T,rule=P_SG_Const)

        def P_BG_Const(model,i,t):
            return model.kappa_bg[i,t] <= (model.P_BG_max[i]/model.sb)
        model.kappa_bg_const = pyo.Constraint(model.B,model.T,rule=P_BG_Const)

        def Q_BG_Const(model,i,t):
            return pyo.inequality(-1*(model.P_SG_max[i]/model.sb),model.q_bg[i,t],model.P_SG_max[i]/model.sb)
        model.q_bg_const = pyo.Constraint(model.B,model.T,rule=Q_BG_Const)

        def V_Limit(model,i,t):
            return pyo.inequality(model.Vmin[i]**2,model.vs[i,t],model.Vmax[i]**2)
        model.v_limit = pyo.Constraint(model.B,model.T,rule=V_Limit)

        def SUB_B(model,sub,t):
            return model.vs[sub,t] == 1
        model.sub_bus = pyo.Constraint(model.refB,model.T,rule=SUB_B)

        ## Battery --------------------------------------------->
        def SOCR(model,i,t):
            if t==1:
                return model.soc[i,t] == model.SOC_init*(model.BT[i]/model.sb) + model.Fi*model.ch[i,t] - model.ds[i,t]/model.Fi
            else:
                return model.soc[i,t] == model.soc[i,t-1] + model.Fi*model.ch[i,t] - model.ds[i,t]/model.Fi
        model.socr = pyo.Constraint(model.A,model.T,rule=SOCR)

        def SOCR3(model,i):
            return model.soc[i,self.Time] == model.SOC_end*(model.BT[i]/model.sb)
        model.socr3 = pyo.Constraint(model.A,rule=SOCR3)

        def Limit_SOC(model,i,t):
            return pyo.inequality((model.BT[i]/model.sb)*model.SOC_min,model.soc[i,t],(model.BT[i]/model.sb)*model.SOC_max)
        model.limit_soc = pyo.Constraint(model.A,model.T,rule=Limit_SOC)

        def CHR(model,i,t):
            pb = model.P_BT_max[i]/model.sb
            return model.ds[i,t] <= pb*(1-model.w[i,t]) - pb*(1-model.E_BT[i])
        model.chr = pyo.Constraint(model.A,model.T,rule=CHR)

        def DSR(model,i,t):
            pb = model.P_BT_max[i]/model.sb
            return model.ch[i,t] <= pb*model.w[i,t]
        model.dsr = pyo.Constraint(model.A,model.T,rule=DSR)

        def W_EBT(model,i,t):
            return model.w[i,t] <= model.E_BT[i]
        model.w_ebt = pyo.Constraint(model.A,model.T,rule=W_EBT)

        return model

    def Solver(self,model):
        self.opt = pyo.SolverFactory(SOLVER_NAME)
        self.opt.options['MIPGap'] = SOLVER_MIP_GAP
        results = self.opt.solve(model)
        return results

    def Export_Results(self,model,results,FileName='Results_EC_Baseline.xlsx'):
        def _safe_value(x):
            v = pyo.value(x,exception=False)
            return np.nan if v is None else float(v)

        def _bus_time_df(component,buses,times,scale=1.0,unit='kW'):
            rows = []
            for i in buses:
                row = {'Bus': int(i)}
                for t in times:
                    row[f't={int(t)} [{unit}]'] = _safe_value(component[i,t])*scale
                rows.append(row)
            return pd.DataFrame(rows)

        def _line_time_df(obj,times,value_getter,unit):
            rows = []
            for (i,j) in obj.L:
                row = {'fbus': int(i),'tbus': int(j)}
                for t in times:
                    row[f't={int(t)} [{unit}]'] = value_getter(i,j,t)
                rows.append(row)
            return pd.DataFrame(rows)

        def _binary_time_df(component,buses,times):
            rows = []
            for i in buses:
                row = {'Bus': int(i)}
                for t in times:
                    row[f't={int(t)} [-]'] = _safe_value(component[i,t])
                rows.append(row)
            return pd.DataFrame(rows)

        summary = pd.DataFrame([{
            'Objective [EUR]': _safe_value(model.FunObj),
            'Solver_Status': str(results.solver.status),
            'Termination_Condition': str(results.solver.termination_condition),
            'Wall_Time [s]': float(getattr(results.solver,'wall_time',0.0) or 0.0),
            'Total_BG [kWh]': sum(_safe_value(model.kappa_bg[i,t])*model.sb*MW_TO_KW for i in model.B for t in model.T),
            'Total_SG [kWh]': sum(_safe_value(model.kappa_sg[i,t])*model.sb*MW_TO_KW for i in model.B for t in model.T),
            'Total_PV [kWh]': sum(_safe_value(model.pg[i,t])*model.sb*MW_TO_KW for i in model.A for t in model.T),
            'Total_Load [kWh]': sum(_safe_value(model.PL[i,t])*MW_TO_KW for i in model.A for t in model.T)
        }])

        EC = {}
        EC['EC_kappa_BG_kW'] = _bus_time_df(model.kappa_bg,model.B,model.T,model.sb*MW_TO_KW,'kW')
        EC['EC_kappa_SG_kW'] = _bus_time_df(model.kappa_sg,model.B,model.T,model.sb*MW_TO_KW,'kW')
        EC['EC_Voltage_pu'] = _bus_time_df(model.vs,model.B,model.T,1.0,'p.u.')
        EC['EC_PV_kW'] = _bus_time_df(model.pg,model.A,model.T,model.sb*MW_TO_KW,'kW')
        EC['EC_PV_Avail_kW'] = pd.DataFrame([{'Bus': int(i),**{f't={int(t)} [kW]': _safe_value(model.DG[i])*_safe_value(model.PG_max[i,t])*MW_TO_KW for t in model.T}} for i in model.A])
        EC['EC_PL_kW'] = pd.DataFrame([{'Bus': int(i),**{f't={int(t)} [kW]': _safe_value(model.PL[i,t])*MW_TO_KW for t in model.T}} for i in model.A])
        EC['EC_QL_kvar'] = pd.DataFrame([{'Bus': int(i),**{f't={int(t)} [kvar]': _safe_value(model.QL[i,t])*MW_TO_KW for t in model.T}} for i in model.B])
        EC['EC_Q_BG_kvar'] = _bus_time_df(model.q_bg,model.B,model.T,model.sb*MW_TO_KW,'kvar')
        EC['EC_P_Flow_kW'] = _line_time_df(model,model.T,lambda i,j,t: _safe_value(model.p[i,j,t])*model.sb*MW_TO_KW,'kW')
        EC['EC_Q_Flow_kvar'] = _line_time_df(model,model.T,lambda i,j,t: _safe_value(model.q[i,j,t])*model.sb*MW_TO_KW,'kvar')
        EC['EC_Loading_pct'] = _line_time_df(model,model.T,lambda i,j,t: 100.0*(np.sqrt(_safe_value(model.p[i,j,t])**2 + _safe_value(model.q[i,j,t])**2)*model.sb/_safe_value(model.s_max[i,j])) if _safe_value(model.s_max[i,j]) > 0 else np.nan,'%')
        EC['EC_Losses_kW'] = _line_time_df(model,model.T,lambda i,j,t: _safe_value(model.R[i,j])*_safe_value(model.l[i,j,t])*model.sb*MW_TO_KW,'kW')
        EC['EC_SOC_kWh'] = _bus_time_df(model.soc,model.A,model.T,model.sb*MW_TO_KW,'kWh')
        EC['EC_CH_kW'] = _bus_time_df(model.ch,model.A,model.T,model.sb*MW_TO_KW,'kW')
        EC['EC_DS_kW'] = _bus_time_df(model.ds,model.A,model.T,model.sb*MW_TO_KW,'kW')
        EC['EC_w'] = _binary_time_df(model.w,model.A,model.T)
        EC['EC_dp_kW'] = _bus_time_df(model.dp,model.A,model.T,model.sb*MW_TO_KW,'kW')

        with pd.ExcelWriter(FileName,engine='openpyxl') as writer:
            summary.to_excel(writer,sheet_name='Summary',index=False)
            for name, df in EC.items():
                df.to_excel(writer,sheet_name=name[:31],index=False)

            for ws in writer.book.worksheets:
                ws.freeze_panes = 'B2'
                ws.auto_filter.ref = ws.dimensions
                for cell in ws[1]:
                    font = copy(cell.font)
                    font.bold = True
                    cell.font = font
                ws.column_dimensions['A'].width = 18
                if ws.max_column >= 2:
                    ws.column_dimensions['B'].width = 14
                if ws.max_column >= 3:
                    ws.column_dimensions['C'].width = 14
                for col_idx in range(4,ws.max_column+1):
                    from openpyxl.utils import get_column_letter
                    ws.column_dimensions[get_column_letter(col_idx)].width = 13

        print(f'Results exported to {FileName}')

class MediumVoltage:
    def __init__(self, name=None):
        self.Time = TIME_HORIZON
        self.refB = REFERENCE_BUS_COUNT
        self.Fi = BATTERY_EFFICIENCY
        self.SOC_min = SOC_MIN
        self.SOC_max = SOC_MAX
        self.EC = list(EC_IDS)
        self.EC_MV_BUS = dict(EC_MV_BUS)
        self.EC_AT_BUS = {bus: e for e, bus in self.EC_MV_BUS.items()}
        self.Agents = []  # Built from MV input data in ReadExcelFile().

    def ReadExcelFile(self, MV_File, EC_Files, EC_Kappa_BG, EC_Kappa_SG):
        self.Buses = pd.read_excel(MV_File, sheet_name='Buses')
        self.Links = pd.read_excel(MV_File, sheet_name='Adj_Matrix')
        self.Lines = pd.read_excel(MV_File, sheet_name='Lines')
        self.Costos_PG = pd.read_excel(MV_File, sheet_name='Costos')
        self.DemandProfiles = pd.read_excel(MV_File, sheet_name='Demand').drop(columns=['Hour'], errors='ignore').reset_index(drop=True)
        self.PVProfiles = pd.read_excel(MV_File, sheet_name='PV').drop(columns=['Hour'], errors='ignore').reset_index(drop=True)
        self.PriceProfiles = pd.read_excel(MV_File, sheet_name='Price').drop(columns=['Hour'], errors='ignore').reset_index(drop=True)

        self.EC_Kappa_BG = EC_Kappa_BG
        self.EC_Kappa_SG = EC_Kappa_SG

        self.buses = len(self.Buses)
        mv_bus_ids = self.Buses['bus_i'].astype(int).tolist() if 'bus_i' in self.Buses.columns else list(range(1, self.buses + 1))
        ref_bus_ids = set(mv_bus_ids[:self.refB])
        ec_bus_ids = set(self.EC_MV_BUS.values())
        unknown_ec_buses = ec_bus_ids.difference(mv_bus_ids)
        if unknown_ec_buses:
            raise ValueError(f'EC connection buses not present in MV input data: {sorted(unknown_ec_buses)}')
        if len(ec_bus_ids) != len(self.EC_MV_BUS):
            raise ValueError('Two ECs cannot be connected to the same MV bus in the current formulation.')
        self.Agents = [i for i in mv_bus_ids if i not in ref_bus_ids]

        self.x = pd.DataFrame(np.zeros([self.buses,self.buses]))
        self.r = pd.DataFrame(np.zeros([self.buses,self.buses]))
        self.Smax = pd.DataFrame(np.zeros([self.buses,self.buses]))

        for k in range(len(self.Lines)):
            i, j = int(self.Lines.loc[k,'fbus']), int(self.Lines.loc[k,'tbus'])
            self.x.loc[i-1,j-1] = self.x.loc[j-1,i-1] = self.Lines.loc[k,'x']
            self.r.loc[i-1,j-1] = self.r.loc[j-1,i-1] = self.Lines.loc[k,'r']
            self.Smax.loc[i-1,j-1] = self.Smax.loc[j-1,i-1] = self.Lines.loc[k,'Smax']

        self.EC_Data = {}
        for e in self.EC:
            buses = pd.read_excel(EC_Files[e], sheet_name='Buses')
            demand = pd.read_excel(EC_Files[e], sheet_name='Demand').drop(columns=['Hour'], errors='ignore').reset_index(drop=True)
            agents = buses.loc[buses['PL'] > 0, 'bus_i'].astype(int).tolist()
            self.EC_Data[e] = {'Buses': buses, 'Demand': demand, 'Agents': agents}

    def Model(self):
        model = pyo.ConcreteModel()

        ## SETS ##
        model.B = pyo.Set(initialize=np.arange(1,self.buses+1))
        model.A = pyo.Set(initialize=self.Agents)
        model.EC = pyo.Set(initialize=self.EC)
        model.refB = pyo.Set(initialize=np.arange(1,self.refB+1))
        model.T = pyo.Set(initialize=np.arange(1,self.Time+1))

        # Keep model.A fixed when an EC is moved.
        def NativeActive_init(model,i):
            return 0 if int(i) in self.EC_AT_BUS else 1
        model.NativeActive = pyo.Param(model.A, initialize=NativeActive_init, within=pyo.Binary)

        def Set_L_init(model):
            return ((i+1,j+1) for i in np.arange(0,self.buses) for j in np.arange(0,self.buses) if self.Links.loc[i,j]==1 if i<j)
        model.L = pyo.Set(dimen=2,initialize=Set_L_init)

        ## PARAMETERS ##
        def PL_Max_init(model,i):
            return model.NativeActive[i]*self.Buses.loc[i-1,'PL']
        model.PL_Max = pyo.Param(model.A,rule=PL_Max_init)

        def PL_init(model,i,t):
            col = 'P_'+str(i)
            if col in self.DemandProfiles.columns:
                return model.NativeActive[i]*self.Buses.loc[i-1,'PL']*self.DemandProfiles.loc[t-1,col]
            else:
                return 0
        model.PL = pyo.Param(model.A,model.T,rule=PL_init)

        def QL_init(model,i,t):
            col = 'P_'+str(i)
            if col in self.DemandProfiles.columns:
                return self.Buses.loc[i-1,'QL']*self.DemandProfiles.loc[t-1,col]
            else:
                return 0
        model.QL = pyo.Param(model.B,model.T,rule=QL_init)

        def DG_init(model,i):
            return model.NativeActive[i]*self.Buses.loc[i-1,'PV']
        model.DG = pyo.Param(model.A,rule=DG_init)

        def BT_init(model,i):
            return model.NativeActive[i]*self.Buses.loc[i-1,'BT']
        model.BT = pyo.Param(model.A,rule=BT_init)

        def E_BT_init(model,i):
            return model.NativeActive[i]*self.Buses.loc[i-1,'E_BT']
        model.E_BT = pyo.Param(model.A,rule=E_BT_init)

        def PVmax_init(model,i,t):
            return self.PVProfiles.loc[t-1,'PG_max']
        model.PV_max = pyo.Param(model.A,model.T,rule=PVmax_init)

        def PG_max_init(model,i):
            return model.NativeActive[i]*self.Buses.loc[i-1,'PGmax']
        model.PG_max = pyo.Param(model.A,rule=PG_max_init)

        def x_init(model,i,j):
            return self.x.loc[i-1,j-1]
        model.X = pyo.Param(model.B,model.B,rule=x_init)

        def r_init(model,i,j):
            return self.r.loc[i-1,j-1]
        model.R = pyo.Param(model.B,model.B,rule=r_init)

        def Price_init(model,t):
            return self.PriceProfiles.loc[t-1,'Price_Spot']
        model.Lambda_BG = pyo.Param(model.T,rule=Price_init)

        def Smax_init(model,i,j):
            return self.Smax.loc[i-1,j-1]
        model.s_max = pyo.Param(model.B,model.B,rule=Smax_init)

        def P_SG_max_init(model,i):
            return self.Buses.loc[i-1,'P_SG_Max']
        model.P_SG_max = pyo.Param(model.B,rule=P_SG_max_init)

        def P_BG_max_init(model,i):
            return self.Buses.loc[i-1,'P_BG_Max']
        model.P_BG_max = pyo.Param(model.B,rule=P_BG_max_init)

        def Vmax_init(model,i):
            return self.Buses.loc[i-1,'Vmax']
        model.Vmax = pyo.Param(model.B,rule=Vmax_init)

        def Vmin_init(model,i):
            return self.Buses.loc[i-1,'Vmin']
        model.Vmin = pyo.Param(model.B,rule=Vmin_init)

        def P_BT_max_init(model,i):
            return model.NativeActive[i]*self.Buses.loc[i-1,'P_BT_max']
        model.P_BT_max = pyo.Param(model.A,rule=P_BT_max_init)

        def Ca_init(model,i):
            return self.Costos_PG.loc[i-1,'a']
        model.Ca = pyo.Param(model.B,rule=Ca_init)

        def Cb_init(model,i):
            return self.Costos_PG.loc[i-1,'b']
        model.Cb = pyo.Param(model.B,rule=Cb_init)

        def Cc_init(model,i):
            return self.Costos_PG.loc[i-1,'c']
        model.Cc = pyo.Param(model.B,rule=Cc_init)

        def EC_Kappa_BG_init(model,e,t):
            return self.EC_Kappa_BG[e,t]
        model.EC_Kappa_BG = pyo.Param(model.EC,model.T,rule=EC_Kappa_BG_init)

        def EC_Kappa_SG_init(model,e,t):
            return self.EC_Kappa_SG[e,t]
        model.EC_Kappa_SG = pyo.Param(model.EC,model.T,rule=EC_Kappa_SG_init)

        def EC_FlexNeg_Max_init(model,e,t):
            data = self.EC_Data[e]
            return sum(EC_FLEX_NEG_MAX_FRACTION*data['Buses'].loc[a-1,'PL']*data['Demand'].loc[t-1,'P_'+str(a)] for a in data['Agents'])
        model.EC_FlexNeg_Max = pyo.Param(model.EC,model.T,rule=EC_FlexNeg_Max_init)

        def EC_FlexPos_Max_init(model,e,t):
            data = self.EC_Data[e]
            return sum(max(data['Buses'].loc[a-1,'PL'] - data['Buses'].loc[a-1,'PL']*data['Demand'].loc[t-1,'P_'+str(a)],0.0) for a in data['Agents'])
        model.EC_FlexPos_Max = pyo.Param(model.EC,model.T,rule=EC_FlexPos_Max_init)

        ## CONSTANTS ##
        model.Fi = self.Fi
        model.SOC_min = self.SOC_min
        model.SOC_max = self.SOC_max
        model.sb = MV_POWER_BASE
        model.C_PV = PV_COST
        model.C_DS = DISCHARGE_COST
        model.C_Flex_MV = MV_FLEX_COST
        model.C_Flex_EC = EC_MV_FLEX_COST
        model.C_Act_EC = EC_ACTIVATION_COST
        model.SOC_init = SOC_INITIAL
        model.SOC_end = SOC_FINAL
        model.epsilon_loss = EPSILON_LOSS

        ## VARIABLES ##
        model.pg = pyo.Var(model.A,model.T,within=pyo.NonNegativeReals,initialize=0)
        model.pv = pyo.Var(model.A,model.T,within=pyo.NonNegativeReals,initialize=0)
        model.vs = pyo.Var(model.B,model.T,initialize=0)
        model.p = pyo.Var(model.L,model.T)
        model.q = pyo.Var(model.L,model.T)
        model.l = pyo.Var(model.L,model.T,within=pyo.NonNegativeReals,initialize=0)
        model.q_bg = pyo.Var(model.B,model.T,within=pyo.Reals,initialize=0)
        model.soc = pyo.Var(model.A,model.T,within=pyo.NonNegativeReals,initialize=0)
        model.ch = pyo.Var(model.A,model.T,within=pyo.NonNegativeReals,initialize=0)
        model.ds = pyo.Var(model.A,model.T,within=pyo.NonNegativeReals,initialize=0)
        model.w = pyo.Var(model.A,model.T,within=pyo.Binary,initialize=0)
        model.kappa_bg = pyo.Var(model.B,model.T,within=pyo.NonNegativeReals,initialize=0)
        model.kappa_sg = pyo.Var(model.B,model.T,within=pyo.NonNegativeReals,initialize=0)
        model.dp = pyo.Var(model.A,model.T,within=pyo.Reals,initialize=0)
        model.loss_alloc = pyo.Var(model.A,model.T,within=pyo.NonNegativeReals,initialize=0)
        model.fx_neg = pyo.Var(model.A,model.T,within=pyo.NonNegativeReals,initialize=0)
        model.fx_pos = pyo.Var(model.A,model.T,within=pyo.NonNegativeReals,initialize=0)
        model.z_fx = pyo.Var(model.A,model.T,within=pyo.Binary,initialize=0)
        model.fx_neg_ec = pyo.Var(model.EC,model.T,within=pyo.NonNegativeReals,initialize=0)
        model.fx_pos_ec = pyo.Var(model.EC,model.T,within=pyo.NonNegativeReals,initialize=0)
        model.y_neg_ec = pyo.Var(model.EC,model.T,within=pyo.Binary,initialize=0)
        model.y_pos_ec = pyo.Var(model.EC,model.T,within=pyo.Binary,initialize=0)
        model.s_fx = pyo.Var(model.L,model.T,within=pyo.NonNegativeReals,initialize=0)
        model.pv_cut = pyo.Var(model.A,model.T,within=pyo.NonNegativeReals,initialize=0)

        ## OBJECTIVE FUNCTION ##
        def Fun_obj(model):
            return sum(model.Lambda_BG[t]*(model.kappa_bg[i,t]*model.sb) for i in model.B for t in model.T) + \
                   sum(model.NativeActive[i]*(model.Ca[i]*(model.pg[i,t]*model.sb)**2 + model.Cb[i]*(model.pg[i,t]*model.sb) + model.Cc[i]) for i in model.A for t in model.T) + \
                   model.epsilon_loss*sum(model.R[i,j]*model.l[i,j,t] for (i,j) in model.L for t in model.T) + \
                   sum(model.pv[i,t]*model.sb*model.C_PV + model.ds[i,t]*model.sb*model.C_DS for i in model.A for t in model.T) +\
                   sum((model.fx_neg[i,t] + model.fx_pos[i,t])*model.sb*model.C_Flex_MV for i in model.A for t in model.T) +\
                   sum((model.fx_neg_ec[e,t] + model.fx_pos_ec[e,t])*model.sb*model.C_Flex_EC + model.C_Act_EC*(model.y_neg_ec[e,t] + model.y_pos_ec[e,t]) for e in model.EC for t in model.T) +\
                   sum(model.pv_cut[i,t]*model.sb*CORRECTIVE_ACTION_PENALTY for i in model.A for t in model.T) + sum(model.s_fx[i,j,t]*model.sb*CORRECTIVE_ACTION_PENALTY for (i,j) in model.L for t in model.T)
        model.FunObj = pyo.Objective(rule=Fun_obj,sense=pyo.minimize)

        ## CONSTRAINTS ##
        ## Power Flow --------------------------------------------->
        def NPFE_P(model,i,t):
            value1 = sum(model.p[m,n,t] for (m,n) in model.L if m==i) - sum(model.p[n,m,t] - model.R[n,m]*model.l[n,m,t] for (n,m) in model.L if m==i)
            if i in model.A:
                rhs = model.dp[i,t]
            else:
                rhs = model.kappa_bg[i,t] - model.kappa_sg[i,t]
            if i in self.EC_AT_BUS:
                e = self.EC_AT_BUS[i]
                rhs += (model.EC_Kappa_SG[e,t] - model.EC_Kappa_BG[e,t])/model.sb + model.fx_neg_ec[e,t] - model.fx_pos_ec[e,t]
            return value1 == rhs
        model.npfe_p = pyo.Constraint(model.B,model.T,rule=NPFE_P)

        def NPFE_Q(model,i,t):
            value2 = sum(model.q[m,n,t] for (m,n) in model.L if m==i) - sum(model.q[n,m,t] - model.X[n,m]*model.l[n,m,t] for (n,m) in model.L if m==i)
            return value2 == model.q_bg[i,t] - (model.QL[i,t]/model.sb)
        model.npfe_q = pyo.Constraint(model.B,model.T,rule=NPFE_Q)

        def Gamma_R(model,i,t):
            return model.pg[i,t] - (model.PL[i,t]/model.sb) + model.fx_neg[i,t] - model.fx_pos[i,t] + model.ds[i,t] - model.ch[i,t] + model.pv[i,t] == model.dp[i,t]
        model.gamma_r = pyo.Constraint(model.A,model.T,rule=Gamma_R)

        ## Demand Flexibility MV Level --------------------------------------------->
        def Fx_Neg_Limit(model,i,t):
            return model.fx_neg[i,t] <= MV_FLEX_NEG_MAX_FRACTION*(model.PL[i,t]/model.sb)
        model.fx_neg_limit = pyo.Constraint(model.A,model.T,rule=Fx_Neg_Limit)

        def Fx_Pos_Limit(model,i,t):
            return model.fx_pos[i,t] <= ((model.PL_Max[i] - model.PL[i,t])/model.sb)
        model.fx_pos_limit = pyo.Constraint(model.A,model.T,rule=Fx_Pos_Limit)

        def Fx_Neg_Direction(model,i,t):
            return model.fx_neg[i,t] <= (model.PL_Max[i]/model.sb)*model.z_fx[i,t]
        model.fx_neg_direction = pyo.Constraint(model.A,model.T,rule=Fx_Neg_Direction)

        def Fx_Pos_Direction(model,i,t):
            return model.fx_pos[i,t] <= (model.PL_Max[i]/model.sb)*(1-model.z_fx[i,t])
        model.fx_pos_direction = pyo.Constraint(model.A,model.T,rule=Fx_Pos_Direction)

        def Fx_Pos_Fx_Neg_Balance(model,i):
            return sum(model.fx_pos[i,t] for t in model.T) == sum(model.fx_neg[i,t] for t in model.T)
        model.fx_pos_fx_neg_bal = pyo.Constraint(model.A,rule=Fx_Pos_Fx_Neg_Balance)


        ## EC Flexibility Activation --------------------------------------------->
        def Fx_Neg_EC_Limit(model,e,t):
            return model.fx_neg_ec[e,t] <= (model.EC_FlexNeg_Max[e,t]/model.sb)*model.y_neg_ec[e,t]
        model.fx_neg_ec_limit = pyo.Constraint(model.EC,model.T,rule=Fx_Neg_EC_Limit)

        def Fx_Pos_EC_Limit(model,e,t):
            return model.fx_pos_ec[e,t] <= (model.EC_FlexPos_Max[e,t]/model.sb)*model.y_pos_ec[e,t]
        model.fx_pos_ec_limit = pyo.Constraint(model.EC,model.T,rule=Fx_Pos_EC_Limit)

        def Y_EC_Direction(model,e,t):
            return model.y_neg_ec[e,t] + model.y_pos_ec[e,t] <= 1
        model.y_ec_direction = pyo.Constraint(model.EC,model.T,rule=Y_EC_Direction)

        def Fx_Pos_Fx_Neg_Balance_EC(model,e):
            return sum(model.fx_pos_ec[e,t] for t in model.T) == sum(model.fx_neg_ec[e,t] for t in model.T)
        model.fx_pos_fx_neg_bal_ec = pyo.Constraint(model.EC,rule=Fx_Pos_Fx_Neg_Balance_EC)


        def PV_Curtailment(model,i,t):
            return model.pv_cut[i,t] == (model.DG[i]/model.sb)*model.PV_max[i,t] - model.pv[i,t]
        model.pv_curtailment = pyo.Constraint(model.A,model.T,rule=PV_Curtailment)

        def Loss_Allocation(model,t):
            return sum(model.loss_alloc[i,t] for i in model.A) == sum(model.R[i,j]*model.l[i,j,t] for (i,j) in model.L)
        model.loss_allocation = pyo.Constraint(model.T,rule=Loss_Allocation)

        def LPFE_R(model,i,j,t):
            return model.vs[j,t] == model.vs[i,t] - 2*(model.R[i,j]*model.p[i,j,t] + model.X[i,j]*model.q[i,j,t]) + (model.R[i,j]**2 + model.X[i,j]**2)*model.l[i,j,t]
        model.lpfe_r = pyo.Constraint(model.L,model.T,rule=LPFE_R)

        def LPFE_Iq(model,i,j,t):
            return (model.p[i,j,t]**2 + model.q[i,j,t]**2) <= model.l[i,j,t]*model.vs[i,t]
        model.lpfe_iq = pyo.Constraint(model.L,model.T,rule=LPFE_Iq)

        def LPFE_Iq2(model,i,j,t):
            return (model.p[i,j,t]**2 + model.q[i,j,t]**2) <= (MV_STAGE2_BASE_LINE_LOADING*model.s_max[i,j]/model.sb + model.s_fx[i,j,t])**2
        model.lpfe_iq2 = pyo.Constraint(model.L,model.T,rule=LPFE_Iq2)

        def S_Flex_Limit(model,i,j,t):
            return model.s_fx[i,j,t] <= LINE_CAPACITY_FLEX_MAX_FRACTION*(model.s_max[i,j]/model.sb)
        model.s_flex_limit = pyo.Constraint(model.L,model.T,rule=S_Flex_Limit)

        def Cap_Limit_PV(model,i,t):
            return pyo.inequality(0,model.pv[i,t],(model.DG[i]/model.sb)*model.PV_max[i,t])
        model.cap_limit_pv = pyo.Constraint(model.A,model.T,rule=Cap_Limit_PV)

        def Cap_Limit_PG(model,i,t):
            return pyo.inequality(0,model.pg[i,t],model.PG_max[i]/model.sb)
        model.cap_limit_pg = pyo.Constraint(model.A,model.T,rule=Cap_Limit_PG)

        def P_SG_Const(model,i,t):
            return model.kappa_sg[i,t] <= (model.P_SG_max[i]/model.sb)
        model.kappa_sg_const = pyo.Constraint(model.B,model.T,rule=P_SG_Const)

        def P_BG_Const(model,i,t):
            return model.kappa_bg[i,t] <= (model.P_BG_max[i]/model.sb)
        model.kappa_bg_const = pyo.Constraint(model.B,model.T,rule=P_BG_Const)

        def Q_BG_Const(model,i,t):
            return pyo.inequality(-1*(model.P_BG_max[i]/model.sb),model.q_bg[i,t],model.P_BG_max[i]/model.sb)
        model.q_bg_const = pyo.Constraint(model.B,model.T,rule=Q_BG_Const)

        def V_Limit(model,i,t):
            return pyo.inequality(model.Vmin[i]**2,model.vs[i,t],model.Vmax[i]**2)
        model.v_limit = pyo.Constraint(model.B,model.T,rule=V_Limit)

        def SUB_B(model,sub,t):
            return model.vs[sub,t] == 1
        model.sub_bus = pyo.Constraint(model.refB,model.T,rule=SUB_B)

        ## Battery --------------------------------------------->
        def SOCR(model,i,t):
            if t==1:
                return model.soc[i,t] == model.SOC_init*(model.BT[i]/model.sb) + model.Fi*model.ch[i,t] - model.ds[i,t]/model.Fi
            else:
                return model.soc[i,t] == model.soc[i,t-1] + model.Fi*model.ch[i,t] - model.ds[i,t]/model.Fi
        model.socr = pyo.Constraint(model.A,model.T,rule=SOCR)

        def SOCR3(model,i):
            return model.soc[i,self.Time] == model.SOC_end*(model.BT[i]/model.sb)
        model.socr3 = pyo.Constraint(model.A,rule=SOCR3)

        def Limit_SOC(model,i,t):
            return pyo.inequality((model.BT[i]/model.sb)*model.SOC_min,model.soc[i,t],(model.BT[i]/model.sb)*model.SOC_max)
        model.limit_soc = pyo.Constraint(model.A,model.T,rule=Limit_SOC)

        def CHR(model,i,t):
            pb = model.P_BT_max[i]/model.sb
            return model.ds[i,t] <= pb*(1-model.w[i,t]) - pb*(1-model.E_BT[i])
        model.chr = pyo.Constraint(model.A,model.T,rule=CHR)

        def DSR(model,i,t):
            pb = model.P_BT_max[i]/model.sb
            return model.ch[i,t] <= pb*model.w[i,t]
        model.dsr = pyo.Constraint(model.A,model.T,rule=DSR)

        def W_EBT(model,i,t):
            return model.w[i,t] <= model.E_BT[i]
        model.w_ebt = pyo.Constraint(model.A,model.T,rule=W_EBT)

        return model

    def Solver(self,model):
        self.opt = pyo.SolverFactory(SOLVER_NAME)
        self.opt.options['MIPGap'] = SOLVER_MIP_GAP
        results = self.opt.solve(model)
        return results

    def Export_Results(self,model,results,FileName='Results_MV_Activation.xlsx'):
        def _safe_value(x):
            v = pyo.value(x,exception=False)
            return np.nan if v is None else float(v)

        def _bus_time_df(component,buses,times,scale=1.0,unit='kW'):
            rows = []
            for i in buses:
                row = {'Bus': int(i)}
                for t in times:
                    row[f't={int(t)} [{unit}]'] = _safe_value(component[i,t])*scale
                rows.append(row)
            return pd.DataFrame(rows)

        def _line_time_df(obj,times,value_getter,unit):
            rows = []
            for (i,j) in obj.L:
                row = {'fbus': int(i),'tbus': int(j)}
                for t in times:
                    row[f't={int(t)} [{unit}]'] = value_getter(i,j,t)
                rows.append(row)
            return pd.DataFrame(rows)

        def _binary_time_df(component,buses,times):
            rows = []
            for i in buses:
                row = {'Bus': int(i)}
                for t in times:
                    row[f't={int(t)} [-]'] = _safe_value(component[i,t])
                rows.append(row)
            return pd.DataFrame(rows)

        summary = pd.DataFrame([{
            'Objective [EUR]': _safe_value(model.FunObj),
            'Solver_Status': str(results.solver.status),
            'Termination_Condition': str(results.solver.termination_condition),
            'Wall_Time [s]': float(getattr(results.solver,'wall_time',0.0) or 0.0),
            'EC_Active_Neg_Hours': sum(round(_safe_value(model.y_neg_ec[e,t])) for e in model.EC for t in model.T),
            'EC_Active_Pos_Hours': sum(round(_safe_value(model.y_pos_ec[e,t])) for e in model.EC for t in model.T),
            'EC_Flex_Neg [kWh]': sum(_safe_value(model.fx_neg_ec[e,t])*model.sb*MW_TO_KW for e in model.EC for t in model.T),
            'EC_Flex_Pos [kWh]': sum(_safe_value(model.fx_pos_ec[e,t])*model.sb*MW_TO_KW for e in model.EC for t in model.T)
        }])

        MV = {}
        MV['MV_kappa_BG_kW'] = _bus_time_df(model.kappa_bg,model.B,model.T,model.sb*MW_TO_KW,'kW')
        MV['MV_kappa_SG_kW'] = _bus_time_df(model.kappa_sg,model.B,model.T,model.sb*MW_TO_KW,'kW')
        MV['MV_Voltage_pu'] = _bus_time_df(model.vs,model.B,model.T,1.0,'p.u.')
        MV['MV_PG_kW'] = _bus_time_df(model.pg,model.A,model.T,model.sb*MW_TO_KW,'kW')
        MV['MV_PV_kW'] = _bus_time_df(model.pv,model.A,model.T,model.sb*MW_TO_KW,'kW')
        MV['MV_PL_kW'] = pd.DataFrame([{'Bus': int(i),**{f't={int(t)} [kW]': _safe_value(model.PL[i,t])*MW_TO_KW for t in model.T}} for i in model.A])
        MV['MV_Q_BG_kvar'] = _bus_time_df(model.q_bg,model.B,model.T,model.sb*MW_TO_KW,'kvar')
        MV['MV_P_Flow_kW'] = _line_time_df(model,model.T,lambda i,j,t: _safe_value(model.p[i,j,t])*model.sb*MW_TO_KW,'kW')
        MV['MV_Q_Flow_kvar'] = _line_time_df(model,model.T,lambda i,j,t: _safe_value(model.q[i,j,t])*model.sb*MW_TO_KW,'kvar')
        MV['MV_Loading_pct'] = _line_time_df(model,model.T,lambda i,j,t: 100.0*(np.sqrt(_safe_value(model.p[i,j,t])**2 + _safe_value(model.q[i,j,t])**2)*model.sb/_safe_value(model.s_max[i,j])) if _safe_value(model.s_max[i,j]) > 0 else np.nan,'%')
        MV['MV_Losses_kW'] = _line_time_df(model,model.T,lambda i,j,t: _safe_value(model.R[i,j])*_safe_value(model.l[i,j,t])*model.sb*MW_TO_KW,'kW')
        MV['MV_SOC_kWh'] = _bus_time_df(model.soc,model.A,model.T,model.sb*MW_TO_KW,'kWh')
        MV['MV_CH_kW'] = _bus_time_df(model.ch,model.A,model.T,model.sb*MW_TO_KW,'kW')
        MV['MV_DS_kW'] = _bus_time_df(model.ds,model.A,model.T,model.sb*MW_TO_KW,'kW')
        MV['MV_w'] = _binary_time_df(model.w,model.A,model.T)
        MV['MV_fx_neg_kW'] = _bus_time_df(model.fx_neg,model.A,model.T,model.sb*MW_TO_KW,'kW')
        MV['MV_fx_pos_kW'] = _bus_time_df(model.fx_pos,model.A,model.T,model.sb*MW_TO_KW,'kW')
        MV['MV_z_fx'] = _binary_time_df(model.z_fx,model.A,model.T)
        MV['MV_PV_Cut_kW'] = _bus_time_df(model.pv_cut,model.A,model.T,model.sb*MW_TO_KW,'kW')
        MV['MV_S_Flex_kVA'] = _line_time_df(model,model.T,lambda i,j,t: _safe_value(model.s_fx[i,j,t])*model.sb*MW_TO_KW,'kVA')
        MV['MV_Demand_Check_kW'] = pd.DataFrame([{'Bus': int(i),**{f't={int(t)} [kW]': (_safe_value(model.pg[i,t]) + _safe_value(model.pv[i,t]) + _safe_value(model.ds[i,t]) - _safe_value(model.ch[i,t]) + _safe_value(model.fx_neg[i,t]) - _safe_value(model.fx_pos[i,t]) - _safe_value(model.dp[i,t]) - _safe_value(model.PL[i,t])/model.sb)*model.sb*MW_TO_KW for t in model.T}} for i in model.A])

        EC = {}
        EC['EC_Base_BG_kW'] = pd.DataFrame([{'MV_Bus': int(self.EC_MV_BUS[e]),**{f't={int(t)} [kW]': _safe_value(model.EC_Kappa_BG[e,t])*MW_TO_KW for t in model.T}} for e in model.EC])
        EC['EC_Base_SG_kW'] = pd.DataFrame([{'MV_Bus': int(self.EC_MV_BUS[e]),**{f't={int(t)} [kW]': _safe_value(model.EC_Kappa_SG[e,t])*MW_TO_KW for t in model.T}} for e in model.EC])
        EC['EC_Base_Net_kW'] = pd.DataFrame([{'MV_Bus': int(self.EC_MV_BUS[e]),**{f't={int(t)} [kW]': (_safe_value(model.EC_Kappa_SG[e,t]) - _safe_value(model.EC_Kappa_BG[e,t]))*MW_TO_KW for t in model.T}} for e in model.EC])
        EC['EC_FlexNeg_Max_kW'] = pd.DataFrame([{'MV_Bus': int(self.EC_MV_BUS[e]),**{f't={int(t)} [kW]': _safe_value(model.EC_FlexNeg_Max[e,t])*MW_TO_KW for t in model.T}} for e in model.EC])
        EC['EC_FlexPos_Max_kW'] = pd.DataFrame([{'MV_Bus': int(self.EC_MV_BUS[e]),**{f't={int(t)} [kW]': _safe_value(model.EC_FlexPos_Max[e,t])*MW_TO_KW for t in model.T}} for e in model.EC])
        EC['EC_fx_neg_MV_kW'] = pd.DataFrame([{'MV_Bus': int(self.EC_MV_BUS[e]),**{f't={int(t)} [kW]': _safe_value(model.fx_neg_ec[e,t])*model.sb*MW_TO_KW for t in model.T}} for e in model.EC])
        EC['EC_fx_pos_MV_kW'] = pd.DataFrame([{'MV_Bus': int(self.EC_MV_BUS[e]),**{f't={int(t)} [kW]': _safe_value(model.fx_pos_ec[e,t])*model.sb*MW_TO_KW for t in model.T}} for e in model.EC])
        EC['EC_Y_neg'] = pd.DataFrame([{'MV_Bus': int(self.EC_MV_BUS[e]),**{f't={int(t)} [-]': _safe_value(model.y_neg_ec[e,t]) for t in model.T}} for e in model.EC])
        EC['EC_Y_pos'] = pd.DataFrame([{'MV_Bus': int(self.EC_MV_BUS[e]),**{f't={int(t)} [-]': _safe_value(model.y_pos_ec[e,t]) for t in model.T}} for e in model.EC])

        with pd.ExcelWriter(FileName,engine='openpyxl') as writer:
            summary.to_excel(writer,sheet_name='Summary',index=False)
            for name, df in MV.items():
                df.to_excel(writer,sheet_name=name[:31],index=False)
            for name, df in EC.items():
                df.to_excel(writer,sheet_name=name[:31],index=False)

            for ws in writer.book.worksheets:
                ws.freeze_panes = 'B2'
                ws.auto_filter.ref = ws.dimensions
                for cell in ws[1]:
                    font = copy(cell.font)
                    font.bold = True
                    cell.font = font
                ws.column_dimensions['A'].width = 18
                if ws.max_column >= 2:
                    ws.column_dimensions['B'].width = 14
                if ws.max_column >= 3:
                    ws.column_dimensions['C'].width = 14
                for col_idx in range(4,ws.max_column+1):
                    from openpyxl.utils import get_column_letter
                    ws.column_dimensions[get_column_letter(col_idx)].width = 13

        print(f'Results exported to {FileName}')

class HighPointRelaxation:
    def __init__(self, name=None):
        self.Time = TIME_HORIZON
        self.refB = REFERENCE_BUS_COUNT
        self.Fi = BATTERY_EFFICIENCY
        self.SOC_min = SOC_MIN
        self.SOC_max = SOC_MAX
        self.Big_M = BIG_M
        self.EC = list(EC_IDS)
        self.EC_MV_BUS = dict(EC_MV_BUS)
        self.EC_AT_BUS = {bus: e for e, bus in self.EC_MV_BUS.items()}
        self.Agents = []  

    def ReadExcelFile(self, MV_File, EC_Files, Y_Neg, Y_Pos):
        # -----------------------------
        # MV 
        # -----------------------------
        self.MV_Links = pd.read_excel(MV_File, sheet_name='Adj_Matrix')
        self.MV_Buses = pd.read_excel(MV_File, sheet_name='Buses')
        self.MV_Lines = pd.read_excel(MV_File, sheet_name='Lines')
        self.MV_Costos_PG = pd.read_excel(MV_File, sheet_name='Costos')
        self.MV_DemandProfiles = pd.read_excel(MV_File, sheet_name='Demand').drop(columns=['Hour'], errors='ignore').reset_index(drop=True)
        self.MV_PVProfiles = pd.read_excel(MV_File, sheet_name='PV').drop(columns=['Hour'], errors='ignore').reset_index(drop=True)
        self.MV_PriceProfiles = pd.read_excel(MV_File, sheet_name='Price').drop(columns=['Hour'], errors='ignore').reset_index(drop=True)

        self.MV_buses = len(self.MV_Buses)
        mv_bus_ids = self.MV_Buses['bus_i'].astype(int).tolist() if 'bus_i' in self.MV_Buses.columns else list(range(1, self.MV_buses + 1))
        ref_bus_ids = set(mv_bus_ids[:self.refB])
        ec_bus_ids = set(self.EC_MV_BUS.values())
        unknown_ec_buses = ec_bus_ids.difference(mv_bus_ids)
        if unknown_ec_buses:
            raise ValueError(f'EC connection buses not present in MV input data: {sorted(unknown_ec_buses)}')
        if len(ec_bus_ids) != len(self.EC_MV_BUS):
            raise ValueError('Two ECs cannot be connected to the same MV bus in the current formulation.')
        self.Agents = [i for i in mv_bus_ids if i not in ref_bus_ids]

        self.MV_x = pd.DataFrame(np.zeros([self.MV_buses,self.MV_buses]))
        self.MV_r = pd.DataFrame(np.zeros([self.MV_buses,self.MV_buses]))
        self.MV_Smax = pd.DataFrame(np.zeros([self.MV_buses,self.MV_buses]))

        for k in range(len(self.MV_Lines)):
            i, j = int(self.MV_Lines.loc[k,'fbus']), int(self.MV_Lines.loc[k,'tbus'])
            self.MV_x.loc[i-1,j-1] = self.MV_x.loc[j-1,i-1] = self.MV_Lines.loc[k,'x']
            self.MV_r.loc[i-1,j-1] = self.MV_r.loc[j-1,i-1] = self.MV_Lines.loc[k,'r']
            self.MV_Smax.loc[i-1,j-1] = self.MV_Smax.loc[j-1,i-1] = self.MV_Lines.loc[k,'Smax']

        # -----------------------------
        # EC 
        # -----------------------------
        self.Y_Neg = Y_Neg
        self.Y_Pos = Y_Pos

        self.EC_Data = {}
        for e in self.EC:
            EC_File = EC_Files[e]
            buses = pd.read_excel(EC_File, sheet_name='Buses')
            links = pd.read_excel(EC_File, sheet_name='Adj_Matrix')
            lines = pd.read_excel(EC_File, sheet_name='Lines')
            demand = pd.read_excel(EC_File, sheet_name='Demand').drop(columns=['Hour'], errors='ignore').reset_index(drop=True)
            pv = pd.read_excel(EC_File, sheet_name='PV').drop(columns=['Hour'], errors='ignore').reset_index(drop=True)
            price = pd.read_excel(EC_File, sheet_name='Price').drop(columns=['Hour'], errors='ignore').reset_index(drop=True)

            agents = buses.loc[buses['PL'] > 0, 'bus_i'].astype(int).tolist()
            nbus = len(buses)
            x = pd.DataFrame(np.zeros([nbus,nbus]))
            r = pd.DataFrame(np.zeros([nbus,nbus]))
            smax = pd.DataFrame(np.zeros([nbus,nbus]))

            for k in range(len(lines)):
                i, j = int(lines.loc[k,'fbus']), int(lines.loc[k,'tbus'])
                x.loc[i-1,j-1] = x.loc[j-1,i-1] = lines.loc[k,'x']
                r.loc[i-1,j-1] = r.loc[j-1,i-1] = lines.loc[k,'r']
                smax.loc[i-1,j-1] = smax.loc[j-1,i-1] = lines.loc[k,'Smax']

            self.EC_Data[e] = {
                'name': e,
                'mv_bus': self.EC_MV_BUS[e],
                'Buses': buses,
                'Links': links,
                'Lines': lines,
                'Agents': agents,
                'Demand': demand,
                'PV': pv,
                'Price': price,
                'buses': nbus,
                'X': x,
                'R': r,
                'Smax': smax,
            }

    def Model(self):
        model = pyo.ConcreteModel()

        ## SETS ##
        model.B = pyo.Set(initialize=np.arange(1,self.MV_buses+1))
        model.A = pyo.Set(initialize=self.Agents)
        model.EC = pyo.Set(initialize=self.EC)
        model.refB = pyo.Set(initialize=np.arange(1,self.refB+1))
        model.T = pyo.Set(initialize=np.arange(1,self.Time+1))

        def NativeActive_init(model,i):
            return 0 if int(i) in self.EC_AT_BUS else 1
        model.NativeActive = pyo.Param(model.A, initialize=NativeActive_init, within=pyo.Binary)

        def Set_L_init(model):
            return ((i+1,j+1) for i in np.arange(0,self.MV_buses) for j in np.arange(0,self.MV_buses) if self.MV_Links.loc[i,j]==1 if i<j)
        model.L = pyo.Set(dimen=2,initialize=Set_L_init)

        ## PARAMETERS ##
        def PL_Max_init(model,i):
            return model.NativeActive[i]*self.MV_Buses.loc[i-1,'PL']
        model.PL_Max = pyo.Param(model.A, rule=PL_Max_init)

        def PL_init(model,i,t):
            col = 'P_'+str(i)
            if col in self.MV_DemandProfiles.columns:
                return model.NativeActive[i]*self.MV_Buses.loc[i-1,'PL']*self.MV_DemandProfiles.loc[t-1,col]
            else:
                return 0
        model.PL = pyo.Param(model.A,model.T, rule=PL_init)

        def QL_init(model,i,t):
            col = 'P_'+str(i)
            if col in self.MV_DemandProfiles.columns:
                return self.MV_Buses.loc[i-1,'QL']*self.MV_DemandProfiles.loc[t-1,col]
            else:
                return 0
        model.QL = pyo.Param(model.B,model.T, rule=QL_init)

        def DG_init(model,i):
            return model.NativeActive[i]*self.MV_Buses.loc[i-1,'PV']
        model.DG = pyo.Param(model.A, rule=DG_init)

        def BT_init(model,i):
            return model.NativeActive[i]*self.MV_Buses.loc[i-1,'BT']
        model.BT = pyo.Param(model.A, rule=BT_init)

        def E_BT_init(model,i):
            return model.NativeActive[i]*self.MV_Buses.loc[i-1,'E_BT']
        model.E_BT = pyo.Param(model.A, rule=E_BT_init)

        def PVmax_init(model,i,t):
            return self.MV_PVProfiles.loc[t-1,'PG_max']
        model.PV_max = pyo.Param(model.A,model.T, rule=PVmax_init)

        def PG_max_init(model,i):
            return model.NativeActive[i]*self.MV_Buses.loc[i-1,'PGmax']
        model.PG_max = pyo.Param(model.A, rule=PG_max_init)

        def x_init(model,i,j):
            return self.MV_x.loc[i-1,j-1]
        model.X = pyo.Param(model.B,model.B,rule=x_init)

        def r_init(model,i,j):
            return self.MV_r.loc[i-1,j-1]
        model.R = pyo.Param(model.B,model.B,rule=r_init)

        def Price_init(model,t):
            return self.MV_PriceProfiles.loc[t-1,'Price_Spot']
        model.Lambda_BG = pyo.Param(model.T, rule=Price_init)

        def Smax_init(model,i,j):
            return self.MV_Smax.loc[i-1,j-1]
        model.s_max = pyo.Param(model.B,model.B,rule=Smax_init)

        def P_SG_max_init(model,i):
            return self.MV_Buses.loc[i-1,'P_SG_Max']
        model.P_SG_max = pyo.Param(model.B, rule=P_SG_max_init)

        def P_BG_max_init(model,i):
            return self.MV_Buses.loc[i-1,'P_BG_Max']
        model.P_BG_max = pyo.Param(model.B, rule=P_BG_max_init)

        def Vmax_init(model,i):
            return self.MV_Buses.loc[i-1,'Vmax']
        model.Vmax = pyo.Param(model.B, rule=Vmax_init)

        def Vmin_init(model,i):
            return self.MV_Buses.loc[i-1,'Vmin']
        model.Vmin = pyo.Param(model.B, rule=Vmin_init)

        def P_BT_max_init(model,i):
            return model.NativeActive[i]*self.MV_Buses.loc[i-1,'P_BT_max']
        model.P_BT_max = pyo.Param(model.A, rule=P_BT_max_init)

        def Ca_init(model,i):
            return self.MV_Costos_PG.loc[i-1,'a']
        model.Ca = pyo.Param(model.B, rule=Ca_init)

        def Cb_init(model,i):
            return self.MV_Costos_PG.loc[i-1,'b']
        model.Cb = pyo.Param(model.B, rule=Cb_init)

        def Cc_init(model,i):
            return self.MV_Costos_PG.loc[i-1,'c']
        model.Cc = pyo.Param(model.B, rule=Cc_init)

        def EC_FlexNeg_Max_init(model,e,t):
            data = self.EC_Data[e]
            return sum(EC_FLEX_NEG_MAX_FRACTION * data['Buses'].loc[a-1,'PL'] * data['Demand'].loc[t-1,'P_'+str(a)] for a in data['Agents'])
        model.EC_FlexNeg_Max = pyo.Param(model.EC,model.T, rule=EC_FlexNeg_Max_init)

        def EC_FlexPos_Max_init(model,e,t):
            data = self.EC_Data[e]
            return sum(max(data['Buses'].loc[a-1,'PL'] - data['Buses'].loc[a-1,'PL'] * data['Demand'].loc[t-1,'P_'+str(a)], 0.0) for a in data['Agents'])
        model.EC_FlexPos_Max = pyo.Param(model.EC,model.T, rule=EC_FlexPos_Max_init)

        def Y_Neg_init(model,e,t):
            return self.Y_Neg[e,t]
        model.Y_Neg = pyo.Param(model.EC,model.T,rule=Y_Neg_init)

        def Y_Pos_init(model,e,t):
            return self.Y_Pos[e,t]
        model.Y_Pos = pyo.Param(model.EC,model.T,rule=Y_Pos_init)

        def Lambda_Flex_UB_init(model,e,t):
            data = self.EC_Data[e]
            lambda_sg = float(data['Price'].loc[t-1,'Price_SG'])
            return LAMBDA_FLEX_UB_SG_FACTOR * lambda_sg
        model.Lambda_Flex_UB = pyo.Param(model.EC, model.T, rule=Lambda_Flex_UB_init)

        def Lambda_Flex_LB_init(model,e,t):
            data = self.EC_Data[e]
            lambda_sg = float(data['Price'].loc[t-1,'Price_SG'])
            return LAMBDA_FLEX_LB_SG_FACTOR * lambda_sg
        model.Lambda_Flex_LB = pyo.Param(model.EC, model.T, rule=Lambda_Flex_LB_init)

        def Lambda_Flex_bounds(model,e,t):
            return (pyo.value(model.Lambda_Flex_LB[e,t]), pyo.value(model.Lambda_Flex_UB[e,t]))

        def Lambda_Flex_init(model,e,t):
            return pyo.value(model.Lambda_Flex_UB[e,t])

        model.Lambda_Flex = pyo.Var(model.EC, model.T,bounds=Lambda_Flex_bounds, initialize=Lambda_Flex_init)

        ##---------------------------------------------------------------------
        model.Fi = self.Fi
        model.SOC_min = self.SOC_min
        model.SOC_max = self.SOC_max
        model.sb = MV_POWER_BASE
        model.MWtoKW = MW_TO_KW
        model.C_PV = PV_COST
        model.C_DS = DISCHARGE_COST
        model.C_Flex_MV = MV_FLEX_COST
        model.C_Flex_EC = EC_MV_FLEX_COST
        model.C_Act_EC = EC_ACTIVATION_COST
        model.SOC_init = SOC_INITIAL
        model.SOC_end = SOC_FINAL
        model.epsilon_loss = EPSILON_LOSS

        ## VARIABLES ##
        model.pg = pyo.Var(model.A,model.T, within = pyo.NonNegativeReals, initialize = 0)
        model.pv = pyo.Var(model.A,model.T, within = pyo.NonNegativeReals, initialize = 0)
        model.vs = pyo.Var(model.B,model.T, initialize = 0)
        model.p = pyo.Var(model.L,model.T)
        model.q = pyo.Var(model.L,model.T)
        model.l = pyo.Var(model.L,model.T, within = pyo.NonNegativeReals, initialize = 0)
        model.q_bg = pyo.Var(model.B,model.T, within = pyo.Reals, initialize = 0)
        model.soc = pyo.Var(model.A,model.T, within = pyo.NonNegativeReals, initialize = 0)
        model.ch = pyo.Var(model.A,model.T, within = pyo.NonNegativeReals, initialize = 0)
        model.ds = pyo.Var(model.A,model.T, within = pyo.NonNegativeReals, initialize = 0)
        model.w = pyo.Var(model.A,model.T, within = pyo.Binary, initialize = 0)
        #model.w = pyo.Var(model.A,model.T,  bounds=(0,1), initialize = 0)
        model.kappa_bg = pyo.Var(model.B,model.T, within = pyo.NonNegativeReals, initialize = 0)
        model.kappa_sg = pyo.Var(model.B,model.T, within = pyo.NonNegativeReals, initialize = 0)
        model.dp = pyo.Var(model.A,model.T, within = pyo.Reals, initialize = 0)
        model.loss_alloc = pyo.Var(model.A,model.T, within = pyo.NonNegativeReals, initialize = 0)

        model.fx_neg = pyo.Var(model.A,model.T, within = pyo.NonNegativeReals, initialize = 0)
        model.fx_pos = pyo.Var(model.A,model.T, within = pyo.NonNegativeReals, initialize = 0)
        model.s_fx = pyo.Var(model.L,model.T, within = pyo.NonNegativeReals, initialize = 0)
        model.pv_cut = pyo.Var(model.A,model.T, within = pyo.NonNegativeReals, initialize = 0)
        model.z_fx = pyo.Var(model.A,model.T, within = pyo.Binary, initialize = 0)

        ## EC BLOCKS ##
        model.LV = pyo.Block(model.EC)
        for e in model.EC:
            self._BuildECBlock(model,model.LV[e],e)

        # Aggregate EC flexibility
        model.FlexNeg_EC = pyo.Var(model.EC, model.T, within=pyo.NonNegativeReals)
        model.FlexPos_EC = pyo.Var(model.EC, model.T, within=pyo.NonNegativeReals)
        model.WFlexNeg_EC = pyo.Var(model.EC, model.T, within=pyo.NonNegativeReals)
        model.WFlexPos_EC = pyo.Var(model.EC, model.T, within=pyo.NonNegativeReals)

        def Aggregate_Flex_Neg(model,e,t):
            return model.FlexNeg_EC[e,t] == sum(model.LV[e].fx_neg[a,t] * model.LV[e].sb for a in model.LV[e].A)
        model.aggregate_flex_neg = pyo.Constraint(model.EC, model.T, rule=Aggregate_Flex_Neg)

        def Aggregate_Flex_Pos(model,e,t):
            return model.FlexPos_EC[e,t] == sum(model.LV[e].fx_pos[a,t] * model.LV[e].sb for a in model.LV[e].A)
        model.aggregate_flex_pos = pyo.Constraint(model.EC, model.T, rule=Aggregate_Flex_Pos)

        # ---------------------------------------------------------------------
        # PIECEWISE McCORMICK 
        # ---------------------------------------------------------------------

        if int(MCCORMICK_LAMBDA_SEGMENTS) < 1:
            raise ValueError('MCCORMICK_LAMBDA_SEGMENTS must be >= 1.')

        model.MC_SEG = pyo.RangeSet(1, int(MCCORMICK_LAMBDA_SEGMENTS))

        def Lambda_Segment_LB_init(model,e,t,s):
            LB = pyo.value(model.Lambda_Flex_LB[e,t])
            UB = pyo.value(model.Lambda_Flex_UB[e,t])
            n = int(MCCORMICK_LAMBDA_SEGMENTS)
            return LB + (UB - LB) * (int(s) - 1) / n
        model.Lambda_Segment_LB = pyo.Param(model.EC, model.T, model.MC_SEG, rule=Lambda_Segment_LB_init)

        def Lambda_Segment_UB_init(model,e,t,s):
            LB = pyo.value(model.Lambda_Flex_LB[e,t])
            UB = pyo.value(model.Lambda_Flex_UB[e,t])
            n = int(MCCORMICK_LAMBDA_SEGMENTS)
            return LB + (UB - LB) * int(s) / n
        model.Lambda_Segment_UB = pyo.Param(model.EC, model.T, model.MC_SEG,rule=Lambda_Segment_UB_init)

        # Segment selector and disaggregated variables.
        model.MC_Segment_Active = pyo.Var(model.EC, model.T, model.MC_SEG,  within=pyo.Binary, initialize=0)
        model.Lambda_Flex_Seg = pyo.Var(model.EC, model.T, model.MC_SEG,within=pyo.Reals, initialize=0)
        model.FlexNeg_EC_Seg = pyo.Var(model.EC, model.T, model.MC_SEG, within=pyo.NonNegativeReals, initialize=0)
        model.FlexPos_EC_Seg = pyo.Var(model.EC, model.T, model.MC_SEG, within=pyo.NonNegativeReals, initialize=0)
        model.WFlexNeg_EC_Seg = pyo.Var(model.EC, model.T, model.MC_SEG,  within=pyo.NonNegativeReals, initialize=0)
        model.WFlexPos_EC_Seg = pyo.Var(model.EC, model.T, model.MC_SEG,  within=pyo.NonNegativeReals, initialize=0)

        def MC_Select_One_Segment(model,e,t):
            return sum(model.MC_Segment_Active[e,t,s] for s in model.MC_SEG) == 1
        model.mc_select_one_segment = pyo.Constraint(model.EC, model.T,    rule=MC_Select_One_Segment)

        # Disaggregation / linking equations.
        def MC_Link_Lambda(model,e,t):
            return model.Lambda_Flex[e,t] == sum(model.Lambda_Flex_Seg[e,t,s] for s in model.MC_SEG)
        model.mc_link_lambda = pyo.Constraint(model.EC, model.T, rule=MC_Link_Lambda)

        def MC_Link_Flex_Neg(model,e,t):
            return model.FlexNeg_EC[e,t] == sum(model.FlexNeg_EC_Seg[e,t,s] for s in model.MC_SEG)
        model.mc_link_flex_neg = pyo.Constraint(model.EC, model.T, rule=MC_Link_Flex_Neg)

        def MC_Link_Flex_Pos(model,e,t):
            return model.FlexPos_EC[e,t] == sum(model.FlexPos_EC_Seg[e,t,s] for s in model.MC_SEG)
        model.mc_link_flex_pos = pyo.Constraint(model.EC, model.T, rule=MC_Link_Flex_Pos)

        def MC_Link_W_Neg(model,e,t):
            return model.WFlexNeg_EC[e,t] == sum(model.WFlexNeg_EC_Seg[e,t,s] for s in model.MC_SEG)
        model.mc_link_w_neg = pyo.Constraint(model.EC, model.T, rule=MC_Link_W_Neg)

        def MC_Link_W_Pos(model,e,t):
            return model.WFlexPos_EC[e,t] == sum(model.WFlexPos_EC_Seg[e,t,s] for s in model.MC_SEG)
        model.mc_link_w_pos = pyo.Constraint(model.EC, model.T, rule=MC_Link_W_Pos)

        def MC_Lambda_Seg_LB(model,e,t,s):
            return model.Lambda_Flex_Seg[e,t,s] >= model.Lambda_Segment_LB[e,t,s] * model.MC_Segment_Active[e,t,s]
        model.mc_lambda_seg_lb = pyo.Constraint(model.EC, model.T, model.MC_SEG,   rule=MC_Lambda_Seg_LB)

        def MC_Lambda_Seg_UB(model,e,t,s):
            return model.Lambda_Flex_Seg[e,t,s] <= model.Lambda_Segment_UB[e,t,s] * model.MC_Segment_Active[e,t,s]
        model.mc_lambda_seg_ub = pyo.Constraint(model.EC, model.T, model.MC_SEG,  rule=MC_Lambda_Seg_UB)

        def MC_FlexNeg_Seg_UB(model,e,t,s):
            Fmax = pyo.value(model.EC_FlexNeg_Max[e,t]) * pyo.value(model.Y_Neg[e,t])
            return model.FlexNeg_EC_Seg[e,t,s] <= Fmax * model.MC_Segment_Active[e,t,s]
        model.mc_flexneg_seg_ub = pyo.Constraint(model.EC, model.T, model.MC_SEG,  rule=MC_FlexNeg_Seg_UB)

        def MC_FlexPos_Seg_UB(model,e,t,s):
            Fmax = pyo.value(model.EC_FlexPos_Max[e,t]) * pyo.value(model.Y_Pos[e,t])
            return model.FlexPos_EC_Seg[e,t,s] <= Fmax * model.MC_Segment_Active[e,t,s]
        model.mc_flexpos_seg_ub = pyo.Constraint(model.EC, model.T, model.MC_SEG,  rule=MC_FlexPos_Seg_UB)

        def PW_McCormick_Neg_1(model,e,t,s):
            L = pyo.value(model.Lambda_Segment_LB[e,t,s])
            return model.WFlexNeg_EC_Seg[e,t,s] >= L * model.FlexNeg_EC_Seg[e,t,s]
        model.pw_mc_neg_1 = pyo.Constraint(model.EC, model.T, model.MC_SEG, rule=PW_McCormick_Neg_1)

        def PW_McCormick_Neg_2(model,e,t,s):
            U = pyo.value(model.Lambda_Segment_UB[e,t,s])
            Fmax = pyo.value(model.EC_FlexNeg_Max[e,t]) * pyo.value(model.Y_Neg[e,t])
            z = model.MC_Segment_Active[e,t,s]
            return model.WFlexNeg_EC_Seg[e,t,s] >= U * model.FlexNeg_EC_Seg[e,t,s] + Fmax * model.Lambda_Flex_Seg[e,t,s] - U * Fmax * z
        model.pw_mc_neg_2 = pyo.Constraint(model.EC, model.T, model.MC_SEG,  rule=PW_McCormick_Neg_2)

        def PW_McCormick_Neg_3(model,e,t,s):
            U = pyo.value(model.Lambda_Segment_UB[e,t,s])
            return model.WFlexNeg_EC_Seg[e,t,s] <= U * model.FlexNeg_EC_Seg[e,t,s]
        model.pw_mc_neg_3 = pyo.Constraint(model.EC, model.T, model.MC_SEG,  rule=PW_McCormick_Neg_3)

        def PW_McCormick_Neg_4(model,e,t,s):
            L = pyo.value(model.Lambda_Segment_LB[e,t,s])
            Fmax = pyo.value(model.EC_FlexNeg_Max[e,t]) * pyo.value(model.Y_Neg[e,t])
            z = model.MC_Segment_Active[e,t,s]
            return model.WFlexNeg_EC_Seg[e,t,s] <= L * model.FlexNeg_EC_Seg[e,t,s] + Fmax * model.Lambda_Flex_Seg[e,t,s] - L * Fmax * z
        model.pw_mc_neg_4 = pyo.Constraint(model.EC, model.T, model.MC_SEG,
                                            rule=PW_McCormick_Neg_4)

        def PW_McCormick_Pos_1(model,e,t,s):
            L = pyo.value(model.Lambda_Segment_LB[e,t,s])
            return model.WFlexPos_EC_Seg[e,t,s] >= L * model.FlexPos_EC_Seg[e,t,s]
        model.pw_mc_pos_1 = pyo.Constraint(model.EC, model.T, model.MC_SEG,
                                            rule=PW_McCormick_Pos_1)

        def PW_McCormick_Pos_2(model,e,t,s):
            U = pyo.value(model.Lambda_Segment_UB[e,t,s])
            Fmax = pyo.value(model.EC_FlexPos_Max[e,t]) * pyo.value(model.Y_Pos[e,t])
            z = model.MC_Segment_Active[e,t,s]
            return model.WFlexPos_EC_Seg[e,t,s] >= U * model.FlexPos_EC_Seg[e,t,s] + Fmax * model.Lambda_Flex_Seg[e,t,s] - U * Fmax * z
        model.pw_mc_pos_2 = pyo.Constraint(model.EC, model.T, model.MC_SEG,
                                            rule=PW_McCormick_Pos_2)

        def PW_McCormick_Pos_3(model,e,t,s):
            U = pyo.value(model.Lambda_Segment_UB[e,t,s])
            return model.WFlexPos_EC_Seg[e,t,s] <= U * model.FlexPos_EC_Seg[e,t,s]
        model.pw_mc_pos_3 = pyo.Constraint(model.EC, model.T, model.MC_SEG,
                                            rule=PW_McCormick_Pos_3)

        def PW_McCormick_Pos_4(model,e,t,s):
            L = pyo.value(model.Lambda_Segment_LB[e,t,s])
            Fmax = pyo.value(model.EC_FlexPos_Max[e,t]) * pyo.value(model.Y_Pos[e,t])
            z = model.MC_Segment_Active[e,t,s]
            return model.WFlexPos_EC_Seg[e,t,s] <= L * model.FlexPos_EC_Seg[e,t,s] + Fmax * model.Lambda_Flex_Seg[e,t,s] - L * Fmax * z
        model.pw_mc_pos_4 = pyo.Constraint(model.EC, model.T, model.MC_SEG,
                                            rule=PW_McCormick_Pos_4)

        def FEC_HPR_rule(model, e):
            block = model.LV[e]
            return (sum(block.Lambda_BG[t] * (block.kappa_bg[i,t] * block.sb) - block.Lambda_SG[t] * (block.kappa_sg[i,t] * block.sb) for i in block.B for t in block.T) + sum(block.pg[i,t] * block.sb * block.C_PV + block.ds[i,t] * block.sb * block.C_DS for i in block.A for t in block.T) + block.epsilon_loss * sum(block.R[i,j] * block.l[i,j,t] for (i,j) in block.L for t in block.T)  + sum( block.C_Flex[i,t] * (block.fx_neg[i,t] + block.fx_pos[i,t]) * block.sb for i in block.A for t in block.T)  - sum(model.WFlexNeg_EC[e,t] + model.WFlexPos_EC[e,t] for t in model.T))
        model.FEC_HPR = pyo.Expression( model.EC,rule=FEC_HPR_rule)

        ## OBJECTIVE FUNCTION ##
        def Fun_obj(model):
            return  sum((model.Lambda_BG[t])*(model.kappa_bg[i,t]*model.sb) for i in model.B for t in model.T) + \
                    sum(model.NativeActive[i]*(model.Ca[i]*(model.pg[i,t]*model.sb)**2 + model.Cb[i]*(model.pg[i,t]*model.sb) + model.Cc[i]) for i in model.A for t in model.T) + \
                    model.epsilon_loss * sum(model.R[i,j] * model.l[i,j,t] for (i,j) in model.L for t in model.T ) + \
                    sum(model.pv[i,t]*model.sb*model.C_PV + model.ds[i,t]*model.sb*model.C_DS for i in model.A for t in model.T) + \
                    sum((model.fx_neg[i,t] + model.fx_pos[i,t])*model.sb*model.C_Flex_MV for i in model.A for t in model.T) + \
                    sum(EC_FLEX_PAYMENT_WEIGHT*(model.WFlexNeg_EC[e,t] + model.WFlexPos_EC[e,t]) + model.C_Act_EC*(model.Y_Neg[e,t] + model.Y_Pos[e,t]) for e in model.EC for t in model.T) +\
                    sum(model.pv_cut[i,t]*model.sb*CORRECTIVE_ACTION_PENALTY for i in model.A for t in model.T) + \
                    sum(model.s_fx[i,j,t]*model.sb*CORRECTIVE_ACTION_PENALTY for (i,j) in model.L for t in model.T)
        model.FunObj = pyo.Objective(rule = Fun_obj, sense = pyo.minimize)

        ## CONSTRAINTS ##
        ## Power Flow --------------------------------------------->
        def NPFE_P (model,i,t):
            value1 = sum(model.p[m,n,t] for (m,n) in model.L if m==i) -sum(model.p[n,m,t] - model.R[n,m]*model.l[n,m,t] for (n,m) in model.L if m==i)
            if i in model.A:
                rhs = model.dp[i,t]
            else:
                rhs = model.kappa_bg[i,t] - model.kappa_sg[i,t]
            if i in self.EC_AT_BUS:
                e = self.EC_AT_BUS[i]
                rhs += sum((model.LV[e].kappa_sg[b,t] - model.LV[e].kappa_bg[b,t]) * model.LV[e].sb / model.sb for b in model.LV[e].B)
            return value1 == rhs
        model.npfe_p = pyo.Constraint(model.B,model.T, rule=NPFE_P)

        def NPFE_Q (model,i,t):
            value2 = sum(model.q[m,n,t] for (m,n) in model.L if m==i) - sum(model.q[n,m,t] - model.X[n,m]*model.l[n,m,t] for (n,m) in model.L if m==i)
            return value2 == model.q_bg[i,t] - (model.QL[i,t]/model.sb)
        model.npfe_q = pyo.Constraint(model.B,model.T, rule=NPFE_Q)

        def Gamma_R (model,i,t):
            return model.pg[i,t] - (model.PL[i,t]/model.sb) + model.fx_neg[i,t] - model.fx_pos[i,t] + model.ds[i,t] - model.ch[i,t] + model.pv[i,t] == model.dp[i,t]
        model.gamma_r = pyo.Constraint(model.A,model.T, rule=Gamma_R)

        ## Demand Flexibility  MV Level--------------------------------------------->
        def Fx_Neg_Limit (model,i,t):
            return model.fx_neg[i,t] <= MV_FLEX_NEG_MAX_FRACTION*(model.PL[i,t]/model.sb)
        model.fx_neg_limit = pyo.Constraint(model.A,model.T, rule=Fx_Neg_Limit)

        def Fx_Pos_Limit (model,i,t):
            return model.fx_pos[i,t] <= ((model.PL_Max[i] - model.PL[i,t])/model.sb)
        model.fx_pos_limit = pyo.Constraint(model.A,model.T, rule=Fx_Pos_Limit)

        def Fx_Neg_Direction (model,i,t):
            return model.fx_neg[i,t] <= (model.PL_Max[i]/model.sb)*model.z_fx[i,t]
        model.fx_neg_direction = pyo.Constraint(model.A,model.T, rule=Fx_Neg_Direction)

        def Fx_Pos_Direction (model,i,t):
            return model.fx_pos[i,t] <= (model.PL_Max[i]/model.sb)*(1-model.z_fx[i,t])
        model.fx_pos_direction = pyo.Constraint(model.A,model.T, rule=Fx_Pos_Direction)

        def Fx_Pos_Fx_Neg_Balance (model,i):
            return sum(model.fx_pos[i,t] for t in model.T) == sum(model.fx_neg[i,t] for t in model.T)
        model.fx_pos_fx_neg_bal = pyo.Constraint(model.A, rule=Fx_Pos_Fx_Neg_Balance)

        def PV_Curtailment (model,i,t):
            return model.pv_cut[i,t] == (model.DG[i]/model.sb)*model.PV_max[i,t] - model.pv[i,t]
        model.pv_curtailment = pyo.Constraint(model.A,model.T, rule=PV_Curtailment)

        def Loss_Allocation(model,t):
            return sum(model.loss_alloc[i,t] for i in model.A) == sum(model.R[i,j] * model.l[i,j,t] for (i,j) in model.L)
        model.loss_allocation = pyo.Constraint(model.T, rule=Loss_Allocation)

        def LPFE_R (model,i,j,t):
            return model.vs[j,t] == model.vs[i,t] - 2*(model.R[i,j]*model.p[i,j,t] + model.X[i,j]*model.q[i,j,t]) + (model.R[i,j]**2 + model.X[i,j]**2)*model.l[i,j,t]
        model.lpfe_r = pyo.Constraint(model.L,model.T, rule=LPFE_R)

        def LPFE_Iq (model,i,j,t):
            return (model.p[i,j,t]**2 + model.q[i,j,t]**2) <= model.l[i,j,t]*model.vs[i,t]
        model.lpfe_iq = pyo.Constraint(model.L,model.T, rule=LPFE_Iq)

        def LPFE_Iq2 (model,i,j,t):
            return (model.p[i,j,t]**2 + model.q[i,j,t]**2) <= (HPR_BASE_LINE_LOADING*model.s_max[i,j]/model.sb + model.s_fx[i,j,t])**2
        model.lpfe_iq2 = pyo.Constraint(model.L,model.T, rule=LPFE_Iq2)

        def S_Flex_Limit (model,i,j,t):
            return model.s_fx[i,j,t] <= LINE_CAPACITY_FLEX_MAX_FRACTION*(model.s_max[i,j]/model.sb)
        model.s_flex_limit = pyo.Constraint(model.L,model.T, rule=S_Flex_Limit)

        def Cap_Limit_PV (model,i,t):
            return pyo.inequality(0,model.pv[i,t],(model.DG[i]/model.sb)*model.PV_max[i,t])
        model.cap_limit_pv = pyo.Constraint(model.A,model.T, rule=Cap_Limit_PV)

        def Cap_Limit_PG (model,i,t):
            return pyo.inequality(0,model.pg[i,t],model.PG_max[i]/model.sb)
        model.cap_limit_pg = pyo.Constraint(model.A,model.T, rule=Cap_Limit_PG)

        def P_SG_Const (model,i,t):
            return model.kappa_sg[i,t] <= (model.P_SG_max[i]/model.sb)
        model.kappa_sg_const = pyo.Constraint(model.B,model.T, rule=P_SG_Const)

        def P_BG_Const (model,i,t):
            return model.kappa_bg[i,t] <= (model.P_BG_max[i]/model.sb)
        model.kappa_bg_const = pyo.Constraint(model.B,model.T, rule=P_BG_Const)

        def Q_BG_Const (model,i,t):
            return pyo.inequality(-1*(model.P_BG_max[i]/model.sb),model.q_bg[i,t],model.P_BG_max[i]/model.sb)
        model.q_bg_const = pyo.Constraint(model.B,model.T, rule=Q_BG_Const)

        def V_Limit (model,i,t):
            return pyo.inequality(model.Vmin[i]**2,model.vs[i,t],model.Vmax[i]**2)
        model.v_limit = pyo.Constraint(model.B,model.T, rule=V_Limit)

        def SUB_B (model,sub,t):
            return model.vs[sub,t] == 1
        model.sub_bus = pyo.Constraint(model.refB,model.T, rule=SUB_B)

        ## Battery --------------------------------------------->
        def SOCR (model,i,t):
            if t==1:
                return model.soc[i,t] == model.SOC_init*(model.BT[i]/model.sb) + model.Fi*model.ch[i,t] - model.ds[i,t]/model.Fi
            else:
                return model.soc[i,t] == model.soc[i,t-1] + model.Fi*model.ch[i,t] - model.ds[i,t]/model.Fi
        model.socr = pyo.Constraint(model.A,model.T, rule=SOCR)

        def SOCR3 (model,i):
            return model.soc[i,self.Time] == model.SOC_end*(model.BT[i]/model.sb)
        model.socr3 = pyo.Constraint(model.A, rule=SOCR3)

        def Limit_SOC (model,i,t):
            return pyo.inequality((model.BT[i]/model.sb)*model.SOC_min,model.soc[i,t],(model.BT[i]/model.sb)*model.SOC_max)
        model.limit_soc = pyo.Constraint(model.A,model.T, rule=Limit_SOC)

        def CHR (model,i,t):
            pb = model.P_BT_max[i]/model.sb
            return model.ds[i,t] <= pb*(1-model.w[i,t]) - pb*(1-model.E_BT[i])
        model.chr = pyo.Constraint(model.A,model.T, rule=CHR)

        def DSR (model,i,t):
            pb = model.P_BT_max[i]/model.sb
            return model.ch[i,t] <= pb*model.w[i,t]
        model.dsr = pyo.Constraint(model.A,model.T, rule=DSR)

        def W_EBT (model,i,t):
            return model.w[i,t] <= model.E_BT[i]
        model.w_ebt = pyo.Constraint(model.A,model.T, rule=W_EBT)

        ##--------------------------------------------------- END CONSTRAINTS

        model.new_cuts = pyo.ConstraintList()

        return model

    def _BuildECBlock(self,model,block,e):
        data = self.EC_Data[e]

        ## SETS ##
        block.B = pyo.Set(initialize=np.arange(1,data['buses']+1))
        block.A = pyo.Set(initialize=data['Agents'])
        block.refB = pyo.Set(initialize=np.arange(1,self.refB+1))
        block.T = pyo.Set(initialize=np.arange(1,self.Time+1))

        def Set_L_init(block):
            return ((i+1,j+1) for i in np.arange(0,data['buses']) for j in np.arange(0,data['buses']) if data['Links'].loc[i,j]==1 if i<j)
        block.L = pyo.Set(dimen=2,initialize=Set_L_init)

        ## PARAMETERS ##
        def PL_Max_init(block,i):
            return data['Buses'].loc[i-1,'PL']
        block.PL_Max = pyo.Param(block.A, rule=PL_Max_init)

        def PL_init(block,i,t):
            return data['Buses'].loc[i-1,'PL']*data['Demand'].loc[t-1,'P_'+str(i)]
        block.PL = pyo.Param(block.A,block.T, rule=PL_init)

        def QL_init(block,i,t):
            if i in block.A:
                return data['Buses'].loc[i-1,'QL']*data['Demand'].loc[t-1,'P_'+str(i)]
            else:
                return 0
        block.QL = pyo.Param(block.B,block.T, rule=QL_init)

        def DG_init(block,i):
            return data['Buses'].loc[i-1,'DG']
        block.DG = pyo.Param(block.A, rule=DG_init)

        def BT_init(block,i):
            return data['Buses'].loc[i-1,'BT']
        block.BT = pyo.Param(block.A, rule=BT_init)

        def E_BT_init(block,i):
            return data['Buses'].loc[i-1,'E_BT']
        block.E_BT = pyo.Param(block.A, rule=E_BT_init)

        def PGmax_init(block,i,t):
            return data['PV'].loc[t-1,'PG_max']
        block.PG_max = pyo.Param(block.A,block.T, rule=PGmax_init)

        def x_init(block,i,j):
            return data['X'].loc[i-1,j-1]
        block.X = pyo.Param(block.B,block.B, rule=x_init)

        def r_init(block,i,j):
            return data['R'].loc[i-1,j-1]
        block.R = pyo.Param(block.B,block.B, rule=r_init)

        def Price_init(block,t):
            return data['Price'].loc[t-1,'Price']
        block.Lambda_BG = pyo.Param(block.T, rule=Price_init)

        def Price_SG_init(block,t):
            return data['Price'].loc[t-1,'Price_SG']
        block.Lambda_SG = pyo.Param(block.T, rule=Price_SG_init)

        def Smax_init(block,i,j):
            return data['Smax'].loc[i-1,j-1]
        block.s_max = pyo.Param(block.B,block.B, rule=Smax_init)

        def P_SG_max_init(block,i):
            return data['Buses'].loc[i-1,'P_SG_max']
        block.P_SG_max = pyo.Param(block.B, rule=P_SG_max_init)

        def P_BG_max_init(block,i):
            return data['Buses'].loc[i-1,'P_BG_max']
        block.P_BG_max = pyo.Param(block.B, rule=P_BG_max_init)

        def Vmax_init(block,i):
            return data['Buses'].loc[i-1,'Vmax']
        block.Vmax = pyo.Param(block.B, rule=Vmax_init)

        def Vmin_init(block,i):
            return data['Buses'].loc[i-1,'Vmin']
        block.Vmin = pyo.Param(block.B, rule=Vmin_init)

        def P_BT_max_init(block,i):
            return data['Buses'].loc[i-1,'P_BT_max']
        block.P_BT_max = pyo.Param(block.A, rule=P_BT_max_init)

        def Autonomy_Index_init(block, i, t):
            pv_available = block.DG[i] * block.PG_max[i,t]
            bess_power   = block.P_BT_max[i]
            load_peak    = block.PL_Max[i]

            if load_peak <= 0:
                return 0
            return min(1.0, (pv_available + bess_power) / load_peak)
        block.Autonomy_Index = pyo.Param(block.A, block.T,rule=Autonomy_Index_init)

        block.C_Flex_Max = EC_FLEX_COST_MAX
        block.C_Flex_Min = EC_FLEX_COST_MIN

        def C_Flex_init(block, i, t):
            return block.C_Flex_Max - (block.C_Flex_Max - block.C_Flex_Min) * block.Autonomy_Index[i,t]
        block.C_Flex = pyo.Param(block.A, block.T,rule=C_Flex_init)

        ##---------------------------------------------------------------------
        block.Fi = self.Fi
        block.SOC_min = self.SOC_min
        block.SOC_max = self.SOC_max
        block.Big_M = self.Big_M
        block.sb = EC_POWER_BASE
        block.C_PV = PV_COST
        block.C_DS = DISCHARGE_COST
        block.SOC_init = SOC_INITIAL
        block.SOC_end = SOC_FINAL
        block.epsilon_loss = EPSILON_LOSS

        ## VARIABLES ##
        block.pg = pyo.Var(block.A,block.T, within = pyo.NonNegativeReals, initialize = 0)
        block.vs = pyo.Var(block.B,block.T, initialize = 0)
        block.p = pyo.Var(block.L,block.T)
        block.q = pyo.Var(block.L,block.T)
        block.l = pyo.Var(block.L,block.T, within = pyo.NonNegativeReals, initialize = 0)
        block.q_bg = pyo.Var(block.B,block.T, within = pyo.Reals, initialize = 0)
        block.soc = pyo.Var(block.A,block.T, within = pyo.NonNegativeReals, initialize = 0)
        block.ch = pyo.Var(block.A,block.T, within = pyo.NonNegativeReals, initialize = 0)
        block.ds = pyo.Var(block.A,block.T, within = pyo.NonNegativeReals, initialize = 0)
        block.w = pyo.Var(block.A,block.T, within = pyo.Binary, initialize = 0)
        block.kappa_bg = pyo.Var(block.B,block.T, within = pyo.NonNegativeReals, initialize = 0)
        block.kappa_sg = pyo.Var(block.B,block.T, within = pyo.NonNegativeReals, initialize = 0)


        block.dp = pyo.Var(block.A,block.T, within = pyo.Reals, initialize = 0)

        block.loss_alloc = pyo.Var(block.A,block.T, within = pyo.NonNegativeReals, initialize = 0)

        block.fx_neg = pyo.Var(block.A,block.T, within = pyo.NonNegativeReals, initialize = 0)
        block.fx_pos = pyo.Var(block.A,block.T, within = pyo.NonNegativeReals, initialize = 0)

        ## EC OBJECTIVE VALUE ##
        def Fun_obj_EC(block):
            return  sum(block.Lambda_BG[t]*(block.kappa_bg[i,t]*block.sb) - block.Lambda_SG[t]*(block.kappa_sg[i,t]*block.sb) for i in block.B for t in block.T) + \
                    sum(block.pg[i,t]*block.sb*block.C_PV + block.ds[i,t]*block.sb*block.C_DS for i in block.A for t in block.T)  - \
                    sum(model.Lambda_Flex[e,t]*block.fx_neg[i,t]*block.sb + model.Lambda_Flex[e,t]*block.fx_pos[i,t]*block.sb for i in block.A for t in block.T) + \
                    sum(block.C_Flex[i,t] *(block.fx_neg[i,t] + block.fx_pos[i,t]) *block.sb for i in block.A for t in block.T)
        block.FunObj = pyo.Expression(rule=Fun_obj_EC)

        ## CONSTRAINTS ##
        ## Power Flow --------------------------------------------->
        def NPFE_P (block,i,t):
            value1 = sum(block.p[m,n,t] for (m,n) in block.L if m==i) -sum(block.p[n,m,t]  for (n,m) in block.L if m==i)
            if i in block.A:
                return value1 == block.dp[i,t]
            else:
                return value1 == block.kappa_bg[i,t] - block.kappa_sg[i,t]
        block.npfe_p = pyo.Constraint(block.B,block.T, rule=NPFE_P)

        def NPFE_Q (block,i,t):
            value2 = sum(block.q[m,n,t] for (m,n) in block.L if m==i) - sum(block.q[n,m,t]  for (n,m) in block.L if m==i)
            return value2 == block.q_bg[i,t] - (block.QL[i,t]/block.sb)
        block.npfe_q = pyo.Constraint(block.B,block.T, rule=NPFE_Q)

        def Gamma_R (block,i,t):
            return block.pg[i,t] - (block.PL[i,t]/block.sb) + block.ds[i,t] - block.ch[i,t] + block.fx_neg[i,t] - block.fx_pos[i,t] == block.dp[i,t]
        block.gamma_r = pyo.Constraint(block.A,block.T, rule=Gamma_R)

        ## LV Flexibility --------------------------------------------->

        def Fx_Neg_Limit (block,i,t):
            return block.fx_neg[i,t] <= EC_FLEX_NEG_MAX_FRACTION*(block.PL[i,t]/block.sb)*model.Y_Neg[e,t]#*block.E_BT[i]
        block.fx_neg_limit = pyo.Constraint(block.A,block.T, rule=Fx_Neg_Limit)

        def Fx_Pos_Limit (block,i,t):
            return block.fx_pos[i,t] <= ((block.PL_Max[i] - block.PL[i,t])/block.sb)*model.Y_Pos[e,t]   #*block.E_BT[i]
        block.fx_pos_limit = pyo.Constraint(block.A,block.T, rule=Fx_Pos_Limit)

        def Fx_Pos_Fx_Neg_Balance (block,i):
            return sum(block.fx_pos[i,t] for t in block.T) == sum(block.fx_neg[i,t] for t in block.T)
        block.fx_pos_fx_neg_bal = pyo.Constraint(block.A, rule=Fx_Pos_Fx_Neg_Balance)

        def Loss_Allocation(block,t):
            return sum(block.loss_alloc[i,t] for i in block.A) == sum(block.R[i,j] * block.l[i,j,t] for (i,j) in block.L)
        block.loss_allocation = pyo.Constraint(block.T, rule=Loss_Allocation)

        def LPFE_R (block,i,j,t):
            return block.vs[j,t] == block.vs[i,t] - 2*(block.R[i,j]*block.p[i,j,t] + block.X[i,j]*block.q[i,j,t]) 
        block.lpfe_r = pyo.Constraint(block.L,block.T, rule=LPFE_R)

        def LPFE_Iq2 (block,i,j,t):
            return (block.p[i,j,t]**2 + block.q[i,j,t]**2) <= (block.s_max[i,j]/block.sb)**2
        block.lpfe_iq2 = pyo.Constraint(block.L,block.T, rule=LPFE_Iq2)

        def Cap_Limit (block,i,t):
            return pyo.inequality(0,block.pg[i,t],(block.DG[i]/block.sb)*block.PG_max[i,t])
        block.cap_limit = pyo.Constraint(block.A,block.T, rule=Cap_Limit)

        def P_SG_Const (block,i,t):
            return block.kappa_sg[i,t] <= (block.P_SG_max[i]/block.sb)
        block.kappa_sg_const = pyo.Constraint(block.B,block.T, rule=P_SG_Const)

        def P_BG_Const (block,i,t):
            return block.kappa_bg[i,t] <= (block.P_BG_max[i]/block.sb)
        block.kappa_bg_const = pyo.Constraint(block.B,block.T, rule=P_BG_Const)

        def Q_BG_Const (block,i,t):
            return pyo.inequality(-1*(block.P_SG_max[i]/block.sb),block.q_bg[i,t],block.P_SG_max[i]/block.sb)
        block.q_bg_const = pyo.Constraint(block.B,block.T, rule=Q_BG_Const)

        def V_Limit (block,i,t):
            return pyo.inequality(block.Vmin[i]**2,block.vs[i,t],block.Vmax[i]**2)
        block.v_limit = pyo.Constraint(block.B,block.T, rule=V_Limit)

        def SUB_B (block,sub,t):
            return block.vs[sub,t] == 1
        block.sub_bus = pyo.Constraint(block.refB,block.T, rule=SUB_B)

        ## Battery --------------------------------------------->
        def SOCR (block,i,t):
            if t==1:
                return block.soc[i,t] == block.SOC_init*(block.BT[i]/block.sb) + block.Fi*block.ch[i,t] - block.ds[i,t]/block.Fi
            else:
                return block.soc[i,t] == block.soc[i,t-1] + block.Fi*block.ch[i,t] - block.ds[i,t]/block.Fi
        block.socr = pyo.Constraint(block.A,block.T, rule=SOCR)

        def SOCR3 (block,i):
            return block.soc[i,self.Time] == block.SOC_end*(block.BT[i]/block.sb)
        block.socr3 = pyo.Constraint(block.A, rule=SOCR3)

        def Limit_SOC (block,i,t):
            return pyo.inequality((block.BT[i]/block.sb)*block.SOC_min,block.soc[i,t],(block.BT[i]/block.sb)*block.SOC_max)
        block.limit_soc = pyo.Constraint(block.A,block.T, rule=Limit_SOC)

        def CHR (block,i,t):
            pb = block.P_BT_max[i]/block.sb
            return block.ds[i,t] <= pb*(1-block.w[i,t]) - pb*(1-block.E_BT[i])
        block.chr = pyo.Constraint(block.A,block.T, rule=CHR)

        def DSR (block,i,t):
            pb = block.P_BT_max[i]/block.sb
            return block.ch[i,t] <= pb*block.w[i,t]
        block.dsr = pyo.Constraint(block.A,block.T, rule=DSR)

        def W_EBT (block,i,t):
            return block.w[i,t] <= block.E_BT[i]
        block.w_ebt = pyo.Constraint(block.A,block.T, rule=W_EBT)

        ##--------------------------------------------------- END EC CONSTRAINTS

    def Follower_Model(self,e):
        data = self.EC_Data[e]
        follower = pyo.ConcreteModel()

        ## SETS ##
        follower.B = pyo.Set(initialize=np.arange(1,data['buses']+1))
        follower.A = pyo.Set(initialize=data['Agents'])
        follower.refB = pyo.Set(initialize=np.arange(1,self.refB+1))
        follower.T = pyo.Set(initialize=np.arange(1,self.Time+1))
        def Set_L_init(follower):
            return ((i+1,j+1) for i in np.arange(0,data['buses']) for j in np.arange(0,data['buses']) if data['Links'].loc[i,j]==1 if i<j)
        follower.L = pyo.Set(dimen=2,initialize=Set_L_init)

        ## PARAMETERS ##
        def PL_Max_init(follower,i):
            return data['Buses'].loc[i-1,'PL']
        follower.PL_Max = pyo.Param(follower.A,rule=PL_Max_init)
        def PL_init(follower,i,t):
            return data['Buses'].loc[i-1,'PL']*data['Demand'].loc[t-1,'P_'+str(i)]
        follower.PL = pyo.Param(follower.A,follower.T,rule=PL_init)
        def QL_init(follower,i,t):
            if i in follower.A:
                return data['Buses'].loc[i-1,'QL']*data['Demand'].loc[t-1,'P_'+str(i)]
            else:
                return 0
        follower.QL = pyo.Param(follower.B,follower.T,rule=QL_init)
        def DG_init(follower,i):
            return data['Buses'].loc[i-1,'DG']
        follower.DG = pyo.Param(follower.A,rule=DG_init)
        def BT_init(follower,i):
            return data['Buses'].loc[i-1,'BT']
        follower.BT = pyo.Param(follower.A,rule=BT_init)
        def E_BT_init(follower,i):
            return data['Buses'].loc[i-1,'E_BT']
        follower.E_BT = pyo.Param(follower.A,rule=E_BT_init)
        def PGmax_init(follower,i,t):
            return data['PV'].loc[t-1,'PG_max']
        follower.PG_max = pyo.Param(follower.A,follower.T,rule=PGmax_init)
        def x_init(follower,i,j):
            return data['X'].loc[i-1,j-1]
        follower.X = pyo.Param(follower.B,follower.B,rule=x_init)
        def r_init(follower,i,j):
            return data['R'].loc[i-1,j-1]
        follower.R = pyo.Param(follower.B,follower.B,rule=r_init)
        def Price_init(follower,t):
            return data['Price'].loc[t-1,'Price']
        follower.Lambda_BG = pyo.Param(follower.T,rule=Price_init)
        def Price_SG_init(follower,t):
            return data['Price'].loc[t-1,'Price_SG']
        follower.Lambda_SG = pyo.Param(follower.T,rule=Price_SG_init)
        follower.Lambda_Flex = pyo.Param(follower.T,initialize=0.0,mutable=True)

        def Y_Neg_init(follower,t):
            return self.Y_Neg[e,t]
        follower.Y_Neg = pyo.Param(follower.T,rule=Y_Neg_init)

        def Y_Pos_init(follower,t):
            return self.Y_Pos[e,t]
        follower.Y_Pos = pyo.Param(follower.T,rule=Y_Pos_init)
        def Smax_init(follower,i,j):
            return data['Smax'].loc[i-1,j-1]
        follower.s_max = pyo.Param(follower.B,follower.B,rule=Smax_init)
        def P_SG_max_init(follower,i):
            return data['Buses'].loc[i-1,'P_SG_max']
        follower.P_SG_max = pyo.Param(follower.B,rule=P_SG_max_init)
        def P_BG_max_init(follower,i):
            return data['Buses'].loc[i-1,'P_BG_max']
        follower.P_BG_max = pyo.Param(follower.B,rule=P_BG_max_init)
        def Vmax_init(follower,i):
            return data['Buses'].loc[i-1,'Vmax']
        follower.Vmax = pyo.Param(follower.B,rule=Vmax_init)
        def Vmin_init(follower,i):
            return data['Buses'].loc[i-1,'Vmin']
        follower.Vmin = pyo.Param(follower.B,rule=Vmin_init)
        def P_BT_max_init(follower,i):
            return data['Buses'].loc[i-1,'P_BT_max']
        follower.P_BT_max = pyo.Param(follower.A,rule=P_BT_max_init)

        def EC_FlexNeg_Max_init(follower,t):
            return sum(EC_FLEX_NEG_MAX_FRACTION * data['Buses'].loc[a-1,'PL'] * data['Demand'].loc[t-1,'P_'+str(a)] for a in data['Agents'])
        follower.EC_FlexNeg_Max = pyo.Param(follower.T,rule=EC_FlexNeg_Max_init)

        def EC_FlexPos_Max_init(follower,t):
            return sum(max(data['Buses'].loc[a-1,'PL'] - data['Buses'].loc[a-1,'PL'] * data['Demand'].loc[t-1,'P_'+str(a)], 0.0) for a in data['Agents'])
        follower.EC_FlexPos_Max = pyo.Param(follower.T,rule=EC_FlexPos_Max_init)

        def Autonomy_Index_init(follower, i, t):
            pv_available = follower.DG[i] * follower.PG_max[i,t]
            bess_power   = follower.P_BT_max[i]
            load_peak    = follower.PL_Max[i]

            if load_peak <= 0:
                return 0
            return min(1.0, (pv_available + bess_power) / load_peak)

        follower.Autonomy_Index = pyo.Param(follower.A, follower.T,rule=Autonomy_Index_init )
        follower.C_Flex_Max = EC_FLEX_COST_MAX
        follower.C_Flex_Min = EC_FLEX_COST_MIN

        def C_Flex_init(follower, i, t):
            return follower.C_Flex_Max - (follower.C_Flex_Max - follower.C_Flex_Min) * follower.Autonomy_Index[i,t]
        follower.C_Flex = pyo.Param(follower.A, follower.T,rule=C_Flex_init)

        ## CONSTANTS ##
        follower.Fi = self.Fi
        follower.SOC_min = self.SOC_min
        follower.SOC_max = self.SOC_max
        follower.Big_M = self.Big_M
        follower.sb = EC_POWER_BASE
        follower.C_PV = PV_COST
        follower.C_DS = DISCHARGE_COST
        follower.SOC_init = SOC_INITIAL
        follower.SOC_end = SOC_FINAL
        follower.epsilon_loss = EPSILON_LOSS

        ## VARIABLES ##
        follower.pg = pyo.Var(follower.A,follower.T,within=pyo.NonNegativeReals,initialize=0)
        follower.vs = pyo.Var(follower.B,follower.T,initialize=0)
        follower.p = pyo.Var(follower.L,follower.T)
        follower.q = pyo.Var(follower.L,follower.T)
        follower.l = pyo.Var(follower.L,follower.T,within=pyo.NonNegativeReals,initialize=0)
        follower.q_bg = pyo.Var(follower.B,follower.T,within=pyo.Reals,initialize=0)
        follower.soc = pyo.Var(follower.A,follower.T,within=pyo.NonNegativeReals,initialize=0)
        follower.ch = pyo.Var(follower.A,follower.T,within=pyo.NonNegativeReals,initialize=0)
        follower.ds = pyo.Var(follower.A,follower.T,within=pyo.NonNegativeReals,initialize=0)
        follower.w = pyo.Var(follower.A,follower.T,within=pyo.Binary,initialize=0)
        follower.kappa_bg = pyo.Var(follower.B,follower.T,within=pyo.NonNegativeReals,initialize=0)
        follower.kappa_sg = pyo.Var(follower.B,follower.T,within=pyo.NonNegativeReals,initialize=0)
        follower.dp = pyo.Var(follower.A,follower.T,within=pyo.Reals,initialize=0)
        follower.loss_alloc = pyo.Var(follower.A,follower.T,within=pyo.NonNegativeReals,initialize=0)
        follower.fx_neg = pyo.Var(follower.A,follower.T,within=pyo.NonNegativeReals,initialize=0)
        follower.fx_pos = pyo.Var(follower.A,follower.T,within=pyo.NonNegativeReals,initialize=0)


        ## OBJECTIVE FUNCTION ##
        def Fun_obj_EC(follower):
            return sum(follower.Lambda_BG[t]*(follower.kappa_bg[i,t]*follower.sb) - follower.Lambda_SG[t]*(follower.kappa_sg[i,t]*follower.sb) for i in follower.B for t in follower.T) + sum(follower.pg[i,t]*follower.sb*follower.C_PV + follower.ds[i,t]*follower.sb*follower.C_DS for i in follower.A for t in follower.T) - sum(follower.Lambda_Flex[t]*(follower.fx_neg[i,t] + follower.fx_pos[i,t])*follower.sb for i in follower.A for t in follower.T) + + sum( follower.C_Flex[i,t] *(follower.fx_neg[i,t] + follower.fx_pos[i,t]) * follower.sb for i in follower.A for t in follower.T)
        follower.FunObj = pyo.Objective(rule=Fun_obj_EC,sense=pyo.minimize)

        ## CONSTRAINTS ##
        ## Power Flow --------------------------------------------->
        def NPFE_P(follower,i,t):
            value1 = sum(follower.p[m,n,t] for (m,n) in follower.L if m==i) - sum(follower.p[n,m,t]  for (n,m) in follower.L if m==i)
            if i in follower.A:
                return value1 == follower.dp[i,t]
            else:
                return value1 == follower.kappa_bg[i,t] - follower.kappa_sg[i,t]
        follower.npfe_p = pyo.Constraint(follower.B,follower.T,rule=NPFE_P)
        def NPFE_Q(follower,i,t):
            value2 = sum(follower.q[m,n,t] for (m,n) in follower.L if m==i) - sum(follower.q[n,m,t]  for (n,m) in follower.L if m==i)
            return value2 == follower.q_bg[i,t] - (follower.QL[i,t]/follower.sb)
        follower.npfe_q = pyo.Constraint(follower.B,follower.T,rule=NPFE_Q)
        def Gamma_R(follower,i,t):
            return follower.pg[i,t] - (follower.PL[i,t]/follower.sb) + follower.ds[i,t] - follower.ch[i,t] + follower.fx_neg[i,t] - follower.fx_pos[i,t] == follower.dp[i,t]
        follower.gamma_r = pyo.Constraint(follower.A,follower.T,rule=Gamma_R)

        ## LV Flexibility --------------------------------------------->
        def Fx_Neg_Limit(follower,i,t):
            return follower.fx_neg[i,t] <= EC_FLEX_NEG_MAX_FRACTION*(follower.PL[i,t]/follower.sb)*follower.Y_Neg[t]#*follower.E_BT[i]
        follower.fx_neg_limit = pyo.Constraint(follower.A,follower.T,rule=Fx_Neg_Limit)

        def Fx_Pos_Limit(follower,i,t):
            return follower.fx_pos[i,t] <= ((follower.PL_Max[i] - follower.PL[i,t])/follower.sb)*follower.Y_Pos[t]#*follower.E_BT[i]
        follower.fx_pos_limit = pyo.Constraint(follower.A,follower.T,rule=Fx_Pos_Limit)

        def Fx_Pos_Fx_Neg_Balance(follower,i):
            return sum(follower.fx_pos[i,t] for t in follower.T) == sum(follower.fx_neg[i,t] for t in follower.T)
        follower.fx_pos_fx_neg_bal = pyo.Constraint(follower.A,rule=Fx_Pos_Fx_Neg_Balance)
        

        def Loss_Allocation(follower,t):
            return sum(follower.loss_alloc[i,t] for i in follower.A) == sum(follower.R[i,j]*follower.l[i,j,t] for (i,j) in follower.L)
        follower.loss_allocation = pyo.Constraint(follower.T,rule=Loss_Allocation)
        def LPFE_R(follower,i,j,t):
            return follower.vs[j,t] == follower.vs[i,t] - 2*(follower.R[i,j]*follower.p[i,j,t] + follower.X[i,j]*follower.q[i,j,t]) 
        follower.lpfe_r = pyo.Constraint(follower.L,follower.T,rule=LPFE_R)

        def LPFE_Iq2(follower,i,j,t):
            return (follower.p[i,j,t]**2 + follower.q[i,j,t]**2) <= (follower.s_max[i,j]/follower.sb)**2
        follower.lpfe_iq2 = pyo.Constraint(follower.L,follower.T,rule=LPFE_Iq2)
        def Cap_Limit(follower,i,t):
            return pyo.inequality(0,follower.pg[i,t],(follower.DG[i]/follower.sb)*follower.PG_max[i,t])
        follower.cap_limit = pyo.Constraint(follower.A,follower.T,rule=Cap_Limit)
        def P_SG_Const(follower,i,t):
            return follower.kappa_sg[i,t] <= (follower.P_SG_max[i]/follower.sb)
        follower.kappa_sg_const = pyo.Constraint(follower.B,follower.T,rule=P_SG_Const)
        def P_BG_Const(follower,i,t):
            return follower.kappa_bg[i,t] <= (follower.P_BG_max[i]/follower.sb)
        follower.kappa_bg_const = pyo.Constraint(follower.B,follower.T,rule=P_BG_Const)
        def Q_BG_Const(follower,i,t):
            return pyo.inequality(-1*(follower.P_SG_max[i]/follower.sb),follower.q_bg[i,t],follower.P_SG_max[i]/follower.sb)
        follower.q_bg_const = pyo.Constraint(follower.B,follower.T,rule=Q_BG_Const)
        def V_Limit(follower,i,t):
            return pyo.inequality(follower.Vmin[i]**2,follower.vs[i,t],follower.Vmax[i]**2)
        follower.v_limit = pyo.Constraint(follower.B,follower.T,rule=V_Limit)
        def SUB_B(follower,sub,t):
            return follower.vs[sub,t] == 1
        follower.sub_bus = pyo.Constraint(follower.refB,follower.T,rule=SUB_B)

        ## Battery --------------------------------------------->
        def SOCR(follower,i,t):
            if t==1:
                return follower.soc[i,t] == follower.SOC_init*(follower.BT[i]/follower.sb) + follower.Fi*follower.ch[i,t] - follower.ds[i,t]/follower.Fi
            else:
                return follower.soc[i,t] == follower.soc[i,t-1] + follower.Fi*follower.ch[i,t] - follower.ds[i,t]/follower.Fi
        follower.socr = pyo.Constraint(follower.A,follower.T,rule=SOCR)

        def SOCR3(follower,i):
            return follower.soc[i,self.Time] == follower.SOC_end*(follower.BT[i]/follower.sb)
        follower.socr3 = pyo.Constraint(follower.A,rule=SOCR3)

        def Limit_SOC(follower,i,t):
            return pyo.inequality((follower.BT[i]/follower.sb)*follower.SOC_min,follower.soc[i,t],(follower.BT[i]/follower.sb)*follower.SOC_max)
        follower.limit_soc = pyo.Constraint(follower.A,follower.T,rule=Limit_SOC)
        def CHR(follower,i,t):
            pb = follower.P_BT_max[i]/follower.sb
            return follower.ds[i,t] <= pb*(1-follower.w[i,t]) - pb*(1-follower.E_BT[i])
        follower.chr = pyo.Constraint(follower.A,follower.T,rule=CHR)
        def DSR(follower,i,t):
            pb = follower.P_BT_max[i]/follower.sb
            return follower.ch[i,t] <= pb*follower.w[i,t]
        follower.dsr = pyo.Constraint(follower.A,follower.T,rule=DSR)
        def W_EBT(follower,i,t):
            return follower.w[i,t] <= follower.E_BT[i]
        follower.w_ebt = pyo.Constraint(follower.A,follower.T,rule=W_EBT)

        return follower

    def Evaluate_HPR_EC_Objective(self, model, e, lambda_k):
        block = model.LV[e]
        value = (sum(pyo.value(block.Lambda_BG[t]) *(pyo.value(block.kappa_bg[i,t]) * block.sb)-
                pyo.value(block.Lambda_SG[t]) *(pyo.value(block.kappa_sg[i,t]) * block.sb) for i in block.B for t in block.T)
            + sum(pyo.value(block.pg[i,t]) * block.sb * block.C_PV +  pyo.value(block.ds[i,t]) * block.sb * block.C_DS for i in block.A for t in block.T )
            + block.epsilon_loss * sum(pyo.value(block.R[i,j]) * pyo.value(block.l[i,j,t]) for (i,j) in block.L for t in block.T)
            + sum( pyo.value(block.C_Flex[i,t]) * (pyo.value(block.fx_neg[i,t]) + pyo.value(block.fx_pos[i,t])) * block.sb for i in block.A for t in block.T)
            - sum(lambda_k[t] *sum((pyo.value(block.fx_neg[a,t]) + pyo.value(block.fx_pos[a,t]) ) * block.sb for a in block.A)for t in block.T ) )
        return float(value)

    def Solve_Follower(self,follower,lambda_k):
        for t in follower.T:
            follower.Lambda_Flex[t] = lambda_k[t]
        opt = pyo.SolverFactory(SOLVER_NAME)
        results = opt.solve(follower)
        term = results.solver.termination_condition
        if term != pyo.TerminationCondition.optimal:
            raise RuntimeError(f"Follower was not solved to optimality. Termination condition: {term}")
        phi_k = float(pyo.value(follower.FunObj))
        follower_wall_time = float(getattr(results.solver, "wall_time", 0.0) or 0.0)
        flex_total_star = {}
        for t in follower.T:
            flex_total_star[t] = sum((pyo.value(follower.fx_neg[a,t]) + pyo.value(follower.fx_pos[a,t]))*follower.sb for a in follower.A)
        return phi_k, flex_total_star, follower_wall_time

    def Export_Results(self,model,followers,history,FileName=f'Results_Bilevel_Coordination_McCk_PW{MCCORMICK_LAMBDA_SEGMENTS}.xlsx'):
        def _safe_value(x):
            v = pyo.value(x,exception=False)
            return np.nan if v is None else float(v)

        def _bus_time_df(component,buses,times,scale=1.0,unit='kW'):
            rows = []
            for i in buses:
                row = {'Bus': int(i)}
                for t in times:
                    row[f't={int(t)} [{unit}]'] = _safe_value(component[i,t])*scale
                rows.append(row)
            return pd.DataFrame(rows)

        def _line_time_df(obj,times,value_getter,unit):
            rows = []
            for (i,j) in obj.L:
                row = {'fbus': int(i),'tbus': int(j)}
                for t in times:
                    row[f't={int(t)} [{unit}]'] = value_getter(i,j,t)
                rows.append(row)
            return pd.DataFrame(rows)

        def _binary_time_df(component,buses,times):
            rows = []
            for i in buses:
                row = {'Bus': int(i)}
                for t in times:
                    row[f't={int(t)} [-]'] = _safe_value(component[i,t])
                rows.append(row)
            return pd.DataFrame(rows)

        hist_rows = []
        for row in history:
            out = {
                'Iteration': row['iteration'],
                'EC': row['EC'],
                'MV_Bus': row['MV_Bus'],
                'Status': row.get('status',''),
                'Cuts_Before': row.get('cuts_before',np.nan),
                'Cuts_After': row.get('cuts_after',np.nan),
                'HPR_Objective': row['HPR_objective'],
                'HPR_Wall_Time [s]': row.get('HPR_wall_time',np.nan),
                'HPR_Lower_Bound': row.get('HPR_LB',np.nan),
                'HPR_Upper_Bound': row.get('HPR_UB',np.nan),
                'HPR_MIP_Gap [-]': row.get('HPR_MIP_gap',np.nan),
                'Phi_Follower': row['Phi'],
                'Follower_Wall_Time [s]': row.get('Follower_wall_time',np.nan),
                'FEC_HPR_True': row['FEC_HPR_true'],
                'FEC_HPR_McCormick': row['FEC_HPR_mcc'],
                'McCormick_Diff': row['McCormick_diff'],
                'True_Gap': row['true_gap'],
                'McCormick_Gap': row['mcc_gap'],
            }
            for t,val in row['lambda'].items():
                out[f'Lambda_t{int(t)} [EUR/MWh]'] = val
            hist_rows.append(out)
        df_history = pd.DataFrame(hist_rows)

        final_rows = []
        for e in model.EC:
            ec_hist = [r for r in history if r['EC']==e]
            last = ec_hist[-1] if ec_hist else {}
            block = model.LV[e]
            follower = followers[e]
            final_rows.append({
                'EC': e,
                'MV_Bus': int(self.EC_MV_BUS[e]),
                'Iterations': max([r['iteration'] for r in ec_hist],default=0),
                'Final_Status': last.get('status',''),
                'HPR_Objective': _safe_value(model.FunObj),
                'Follower_Objective_Phi': _safe_value(follower.FunObj),
                'FEC_HPR_True': last.get('FEC_HPR_true',np.nan),
                'FEC_HPR_McCormick': last.get('FEC_HPR_mcc',np.nan),
                'McCormick_Diff': last.get('McCormick_diff',np.nan),
                'True_Gap': last.get('true_gap',np.nan),
                'McCormick_Gap': last.get('mcc_gap',np.nan),
                'Total_HPR_EC_Flex [kWh]': sum((_safe_value(block.fx_neg[a,t])+_safe_value(block.fx_pos[a,t]))*block.sb*MW_TO_KW for a in block.A for t in block.T),
                'Total_Follower_Flex [kWh]': sum((_safe_value(follower.fx_neg[a,t])+_safe_value(follower.fx_pos[a,t]))*follower.sb*MW_TO_KW for a in follower.A for t in follower.T),
            })
        final_summary = pd.DataFrame(final_rows)
        final_summary['Total_Cuts'] = len(model.new_cuts)

        exchange_rows = []
        for e in model.EC:
            block = model.LV[e]
            follower = followers[e]
            for t in model.T:
                hpr_neg = sum(_safe_value(block.fx_neg[a,t])*block.sb*MW_TO_KW for a in block.A)
                hpr_pos = sum(_safe_value(block.fx_pos[a,t])*block.sb*MW_TO_KW for a in block.A)
                fol_neg = sum(_safe_value(follower.fx_neg[a,t])*follower.sb*MW_TO_KW for a in follower.A)
                fol_pos = sum(_safe_value(follower.fx_pos[a,t])*follower.sb*MW_TO_KW for a in follower.A)
                hpr_bg = sum(_safe_value(block.kappa_bg[b,t])*block.sb*MW_TO_KW for b in block.B)
                hpr_sg = sum(_safe_value(block.kappa_sg[b,t])*block.sb*MW_TO_KW for b in block.B)
                fol_bg = sum(_safe_value(follower.kappa_bg[b,t])*follower.sb*MW_TO_KW for b in follower.B)
                fol_sg = sum(_safe_value(follower.kappa_sg[b,t])*follower.sb*MW_TO_KW for b in follower.B)
                exact_product = _safe_value(model.Lambda_Flex[e,t])*(hpr_neg+hpr_pos)/MW_TO_KW
                mcc_product = _safe_value(model.WFlexNeg_EC[e,t])+_safe_value(model.WFlexPos_EC[e,t])
                exchange_rows.append({
                    'EC': e, 'MV_Bus': int(self.EC_MV_BUS[e]), 'Hour': int(t),
                    'Lambda_Flex [EUR/MWh]': _safe_value(model.Lambda_Flex[e,t]),
                    'HPR_EC_Fx_Neg [kW]': hpr_neg, 'HPR_EC_Fx_Pos [kW]': hpr_pos,
                    'HPR_EC_Fx_Total [kW]': hpr_neg+hpr_pos,
                    'Follower_Fx_Neg [kW]': fol_neg, 'Follower_Fx_Pos [kW]': fol_pos,
                    'Follower_Fx_Total [kW]': fol_neg+fol_pos,
                    'Flex_Diff_HPR_minus_Follower [kW]': (hpr_neg+hpr_pos)-(fol_neg+fol_pos),
                    'HPR_EC_Buy_from_MV [kW]': hpr_bg, 'HPR_EC_Sell_to_MV [kW]': hpr_sg,
                    'Follower_Buy_from_MV [kW]': fol_bg, 'Follower_Sell_to_MV [kW]': fol_sg,
                    'Exchange_Diff_HPR_minus_Follower [kW]': (hpr_sg-hpr_bg)-(fol_sg-fol_bg),
                    'Lambda_x_HPR_Flex_True [EUR]': exact_product,
                    'WFlex_McCormick [EUR]': mcc_product,
                    'McCormick_Diff [EUR]': mcc_product-exact_product,
                    'Y_neg [-]': _safe_value(model.Y_Neg[e,t]), 'Y_pos [-]': _safe_value(model.Y_Pos[e,t]),
                })
        df_exchange = pd.DataFrame(exchange_rows)

        lambda_rows = []
        for e in model.EC:
            for t in model.T:
                lambda_rows.append({
                    'EC': e,
                    'MV_Bus': int(self.EC_MV_BUS[e]),
                    'Hour': int(t),
                    'Lambda_Flex [EUR/MWh]': _safe_value(model.Lambda_Flex[e,t]),
                    'Lambda_Max [EUR/MWh]': _safe_value(model.Lambda_Flex_UB[e,t]),
                    'Lambda_Min [EUR/MWh]': _safe_value(model.Lambda_Flex_LB[e,t]),
                    'McCormick_Segments [-]': int(MCCORMICK_LAMBDA_SEGMENTS),
                    'Selected_Segment [-]': next((int(s) for s in model.MC_SEG if _safe_value(model.MC_Segment_Active[e,t,s]) > 0.5), np.nan),
                    'Selected_Segment_LB [EUR/MWh]': next((_safe_value(model.Lambda_Segment_LB[e,t,s]) for s in model.MC_SEG if _safe_value(model.MC_Segment_Active[e,t,s]) > 0.5), np.nan),
                    'Selected_Segment_UB [EUR/MWh]': next((_safe_value(model.Lambda_Segment_UB[e,t,s]) for s in model.MC_SEG if _safe_value(model.MC_Segment_Active[e,t,s]) > 0.5), np.nan),
                })
        df_lambda = pd.DataFrame(lambda_rows)

        MV = {}
        MV['MV_kappa_BG_kW'] = _bus_time_df(model.kappa_bg,model.B,model.T,model.sb*MW_TO_KW,'kW')
        MV['MV_kappa_SG_kW'] = _bus_time_df(model.kappa_sg,model.B,model.T,model.sb*MW_TO_KW,'kW')
        MV['MV_Voltage_pu'] = _bus_time_df(model.vs,model.B,model.T,1.0,'p.u.')
        MV['MV_PG_kW'] = _bus_time_df(model.pg,model.A,model.T,model.sb*MW_TO_KW,'kW')
        MV['MV_PV_kW'] = _bus_time_df(model.pv,model.A,model.T,model.sb*MW_TO_KW,'kW')
        MV['MV_PV_Avail_kW'] = pd.DataFrame([{'Bus': int(i),**{f't={int(t)} [kW]': _safe_value(model.DG[i])*_safe_value(model.PV_max[i,t])*MW_TO_KW for t in model.T}} for i in model.A])
        MV['MV_PL_kW'] = pd.DataFrame([{'Bus': int(i),**{f't={int(t)} [kW]': _safe_value(model.PL[i,t])*MW_TO_KW for t in model.T}} for i in model.A])
        MV['MV_Fx_Neg_kW'] = _bus_time_df(model.fx_neg,model.A,model.T,model.sb*MW_TO_KW,'kW')
        MV['MV_Fx_Pos_kW'] = _bus_time_df(model.fx_pos,model.A,model.T,model.sb*MW_TO_KW,'kW')
        MV['MV_Q_BG_kvar'] = _bus_time_df(model.q_bg,model.B,model.T,model.sb*MW_TO_KW,'kvar')
        MV['MV_P_Flow_kW'] = _line_time_df(model,model.T,lambda i,j,t: _safe_value(model.p[i,j,t])*model.sb*MW_TO_KW,'kW')
        MV['MV_Q_Flow_kvar'] = _line_time_df(model,model.T,lambda i,j,t: _safe_value(model.q[i,j,t])*model.sb*MW_TO_KW,'kvar')
        MV['MV_Loading_pct'] = _line_time_df(model,model.T,lambda i,j,t: 100.0*np.sqrt(_safe_value(model.p[i,j,t])**2+_safe_value(model.q[i,j,t])**2)*model.sb/_safe_value(model.s_max[i,j]) if _safe_value(model.s_max[i,j])>0 else np.nan,'%')
        MV['MV_Losses_kW'] = _line_time_df(model,model.T,lambda i,j,t: _safe_value(model.R[i,j])*_safe_value(model.l[i,j,t])*model.sb*MW_TO_KW,'kW')
        MV['MV_SOC_kWh'] = _bus_time_df(model.soc,model.A,model.T,model.sb*MW_TO_KW,'kWh')
        MV['MV_CH_kW'] = _bus_time_df(model.ch,model.A,model.T,model.sb*MW_TO_KW,'kW')
        MV['MV_DS_kW'] = _bus_time_df(model.ds,model.A,model.T,model.sb*MW_TO_KW,'kW')
        MV['MV_w'] = _binary_time_df(model.w,model.A,model.T)
        MV['MV_dp_kW'] = _bus_time_df(model.dp,model.A,model.T,model.sb*MW_TO_KW,'kW')

        with pd.ExcelWriter(FileName,engine='openpyxl') as writer:
            final_summary.to_excel(writer,sheet_name='Summary',index=False)
            df_history.to_excel(writer,sheet_name='Algorithm_History',index=False)
            df_exchange.to_excel(writer,sheet_name='EC_HPR_vs_Follower',index=False)
            df_lambda.to_excel(writer,sheet_name='Lambda',index=False)
            for name,df in MV.items():
                df.to_excel(writer,sheet_name=name[:31],index=False)

            for e in model.EC:
                label = e
                block = model.LV[e]
                follower = followers[e]
                HEC = {
                    f'{label}_HPR_BG': _bus_time_df(block.kappa_bg,block.B,block.T,block.sb*MW_TO_KW,'kW'),
                    f'{label}_HPR_SG': _bus_time_df(block.kappa_sg,block.B,block.T,block.sb*MW_TO_KW,'kW'),
                    f'{label}_HPR_V': _bus_time_df(block.vs,block.B,block.T,1.0,'p.u.'),
                    f'{label}_HPR_PV': _bus_time_df(block.pg,block.A,block.T,block.sb*MW_TO_KW,'kW'),
                    f'{label}_HPR_PL': pd.DataFrame([{'Bus': int(i),**{f't={int(t)} [kW]': _safe_value(block.PL[i,t])*MW_TO_KW for t in block.T}} for i in block.A]),
                    f'{label}_HPR_FxNeg': _bus_time_df(block.fx_neg,block.A,block.T,block.sb*MW_TO_KW,'kW'),
                    f'{label}_HPR_FxPos': _bus_time_df(block.fx_pos,block.A,block.T,block.sb*MW_TO_KW,'kW'),
                    f'{label}_HPR_SOC': _bus_time_df(block.soc,block.A,block.T,block.sb*MW_TO_KW,'kWh'),
                    f'{label}_HPR_CH': _bus_time_df(block.ch,block.A,block.T,block.sb*MW_TO_KW,'kW'),
                    f'{label}_HPR_DS': _bus_time_df(block.ds,block.A,block.T,block.sb*MW_TO_KW,'kW'),
                    f'{label}_HPR_dp': _bus_time_df(block.dp,block.A,block.T,block.sb*MW_TO_KW,'kW'),
                    f'{label}_FOL_BG': _bus_time_df(follower.kappa_bg,follower.B,follower.T,follower.sb*MW_TO_KW,'kW'),
                    f'{label}_FOL_SG': _bus_time_df(follower.kappa_sg,follower.B,follower.T,follower.sb*MW_TO_KW,'kW'),
                    f'{label}_FOL_V': _bus_time_df(follower.vs,follower.B,follower.T,1.0,'p.u.'),
                    f'{label}_FOL_PV': _bus_time_df(follower.pg,follower.A,follower.T,follower.sb*MW_TO_KW,'kW'),
                    f'{label}_FOL_FxNeg': _bus_time_df(follower.fx_neg,follower.A,follower.T,follower.sb*MW_TO_KW,'kW'),
                    f'{label}_FOL_FxPos': _bus_time_df(follower.fx_pos,follower.A,follower.T,follower.sb*MW_TO_KW,'kW'),
                    f'{label}_FOL_SOC': _bus_time_df(follower.soc,follower.A,follower.T,follower.sb*MW_TO_KW,'kWh'),
                    f'{label}_FOL_CH': _bus_time_df(follower.ch,follower.A,follower.T,follower.sb*MW_TO_KW,'kW'),
                    f'{label}_FOL_DS': _bus_time_df(follower.ds,follower.A,follower.T,follower.sb*MW_TO_KW,'kW'),
                    f'{label}_FOL_dp': _bus_time_df(follower.dp,follower.A,follower.T,follower.sb*MW_TO_KW,'kW'),
                }
                for name,df in HEC.items():
                    df.to_excel(writer,sheet_name=name[:31],index=False)

            for ws in writer.book.worksheets:
                ws.freeze_panes = 'B2'
                ws.auto_filter.ref = ws.dimensions
                for cell in ws[1]:
                    font = copy(cell.font)
                    font.bold = True
                    cell.font = font
                ws.column_dimensions['A'].width = 18
                if ws.max_column >= 2: ws.column_dimensions['B'].width = 14
                if ws.max_column >= 3: ws.column_dimensions['C'].width = 14
                for col_idx in range(4,ws.max_column+1):
                    from openpyxl.utils import get_column_letter
                    ws.column_dimensions[get_column_letter(col_idx)].width = 13

        print(f'Results exported to {FileName}')

    def Solver(self,model,WarmStart=False):
        self.opt = pyo.SolverFactory(SOLVER_NAME)
        self.opt.options["MIPGap"] = SOLVER_MIP_GAP
        #self.opt.options["PreMIQCPForm"] = 1
        results = self.opt.solve(model,warmstart=WarmStart)
        return results

    def Export_Final_Summary(self,model,followers,FileName=f'Results_Final_Summary_Bilevel_McCk_PW{MCCORMICK_LAMBDA_SEGMENTS}.xlsx'):
        def _safe_value(x):
            v = pyo.value(x,exception=False)
            return np.nan if v is None else float(v)

        objective_rows = [{
            'System': 'MV',
            'MV_Bus': np.nan,
            'Final_Objective [EUR]': _safe_value(model.FunObj),
        }]

        for e in model.EC:
            follower = followers[e]
            objective_rows.append({
                'System': e,
                'MV_Bus': int(self.EC_MV_BUS[e]),
                'Final_Objective [EUR]': _safe_value(follower.FunObj),
            })

        acceptance_rows = []
        for e in model.EC:
            follower = followers[e]
            for t in model.T:
                y_neg = _safe_value(model.Y_Neg[e,t])
                y_pos = _safe_value(model.Y_Pos[e,t])
                activation = y_neg + y_pos
                accepted_price = _safe_value(model.Lambda_Flex[e,t]) * activation
                accepted_neg = sum(_safe_value(follower.fx_neg[a,t])*follower.sb*MW_TO_KW for a in follower.A)
                accepted_pos = sum(_safe_value(follower.fx_pos[a,t])*follower.sb*MW_TO_KW for a in follower.A)

                acceptance_rows.append({
                    'EC': e,
                    'MV_Bus': int(self.EC_MV_BUS[e]),
                    'Hour': int(t),
                    'Accepted_Price [EUR/MWh]': accepted_price,
                    'Accepted_Neg [kW]': accepted_neg,
                    'Accepted_Pos [kW]': accepted_pos,
                    'Y_neg [-]': y_neg,
                    'Y_pos [-]': y_pos,
                })

        with pd.ExcelWriter(FileName,engine='openpyxl') as writer:
            pd.DataFrame(objective_rows).to_excel(writer,sheet_name='Final_Objectives',index=False)
            pd.DataFrame(acceptance_rows).to_excel(writer,sheet_name='Accepted_Flexibility',index=False)

            for ws in writer.book.worksheets:
                ws.freeze_panes = 'A2'
                ws.auto_filter.ref = ws.dimensions
                for cell in ws[1]:
                    font = copy(cell.font)
                    font.bold = True
                    cell.font = font
                for column_cells in ws.columns:
                    max_length = 0
                    column_letter = column_cells[0].column_letter
                    for cell in column_cells:
                        value = '' if cell.value is None else str(cell.value)
                        max_length = max(max_length,len(value))
                    ws.column_dimensions[column_letter].width = min(max(max_length+2,12),28)

        print(f'Results exported to {FileName}')

    def Algorithm(self,model,followers,MaxIterations=MAX_ITERATIONS,OptimalityTolerance=OPTIMALITY_TOLERANCE):
        history = []

        for k in range(1,MaxIterations+1):

            ## STEP 1: SOLVE HPR ##
            results = self.Solver(model,WarmStart=(k > 1))
            term = results.solver.termination_condition
            if term not in [pyo.TerminationCondition.optimal,pyo.TerminationCondition.feasible]:
                raise RuntimeError(f"HPR failed at iteration {k}. Termination condition: {term}")

            HPR_obj = float(pyo.value(model.FunObj))
            HPR_wall_time = float(getattr(results.solver,'wall_time',0.0) or 0.0)

            try:
                HPR_LB = float(results.problem.lower_bound)
                HPR_UB = float(results.problem.upper_bound)
                HPR_MIP_gap = abs(HPR_UB-HPR_LB)/max(1.0,abs(HPR_UB))
            except Exception:
                HPR_LB = float('nan')
                HPR_UB = float('nan')
                HPR_MIP_gap = float('nan')

            cuts_before_iteration = len(model.new_cuts)
            iteration_results = {}
            any_overshoot = False
            all_converged = True

            ## STEP 2-5: SOLVE EACH FOLLOWER AND EVALUATE ITS GAP ##
            for e in model.EC:
                follower = followers[e]
                lambda_k = {t: pyo.value(model.Lambda_Flex[e,t]) for t in model.T}
                FEC_HPR_true = self.Evaluate_HPR_EC_Objective(model,e,lambda_k)
                FEC_HPR_mcc = float(pyo.value(model.FEC_HPR[e]))
                McCormick_diff = FEC_HPR_true-FEC_HPR_mcc
                phi_k,flex_total_star,follower_wall_time = self.Solve_Follower(follower,lambda_k)
                follower_gap_true = FEC_HPR_true-phi_k
                follower_gap_mcc = FEC_HPR_mcc-phi_k

                if abs(follower_gap_mcc) <= OptimalityTolerance:
                    status = 'MCC_CONVERGED'
                elif follower_gap_mcc > OptimalityTolerance:
                    status = 'CUT'
                    all_converged = False
                else:
                    status = 'MCC_OVERSHOOT'
                    all_converged = False
                    any_overshoot = True

                iteration_results[e] = {
                    'lambda': lambda_k,
                    'FEC_HPR_true': FEC_HPR_true,
                    'FEC_HPR_mcc': FEC_HPR_mcc,
                    'McCormick_diff': McCormick_diff,
                    'Phi': phi_k,
                    'Follower_wall_time': follower_wall_time,
                    'true_gap': follower_gap_true,
                    'mcc_gap': follower_gap_mcc,
                    'flex_total_star': flex_total_star,
                    'status': status,
                }

            ## STEP 6: ADD ONE CUT FOR EACH NON-CONVERGED EC ##
            cuts_added = 0
            for e in model.EC:
                info = iteration_results[e]
                if info['mcc_gap'] > OptimalityTolerance:
                    rhs = info['Phi'] - sum(info['flex_total_star'][t]*(model.Lambda_Flex[e,t]-info['lambda'][t]) for t in model.T)
                    model.new_cuts.add(model.FEC_HPR[e] <= rhs)
                    cuts_added += 1

            cuts_after_iteration = len(model.new_cuts)

            for e in model.EC:
                info = iteration_results[e]
                history.append({
                    'iteration': k,
                    'EC': e,
                    'MV_Bus': int(self.EC_MV_BUS[e]),
                    'status': info['status'],
                    'cuts_before': cuts_before_iteration,
                    'cuts_after': cuts_after_iteration,
                    'HPR_objective': HPR_obj,
                    'HPR_wall_time': HPR_wall_time,
                    'HPR_LB': HPR_LB,
                    'HPR_UB': HPR_UB,
                    'HPR_MIP_gap': HPR_MIP_gap,
                    'lambda': info['lambda'].copy(),
                    'FEC_HPR_true': info['FEC_HPR_true'],
                    'FEC_HPR_mcc': info['FEC_HPR_mcc'],
                    'McCormick_diff': info['McCormick_diff'],
                    'Phi': info['Phi'],
                    'Follower_wall_time': info['Follower_wall_time'],
                    'true_gap': info['true_gap'],
                    'mcc_gap': info['mcc_gap'],
                })

                print(
                    f"Iter {k:02d} | {e}(bus {self.EC_MV_BUS[e]}) | HPR={HPR_obj:.6f} | HPR_t={HPR_wall_time:.2f}s | "
                    f"MIPgap={HPR_MIP_gap:.3e} | Phi={info['Phi']:.6f} | "
                    f"FEC_true={info['FEC_HPR_true']:.6f} | FEC_McC={info['FEC_HPR_mcc']:.6f} | "
                    f"McDiff={info['McCormick_diff']:.6f} | TrueGap={info['true_gap']:.6f} | "
                    f"McGap={info['mcc_gap']:.6f} | Fol_t={info['Follower_wall_time']:.2f}s | {info['status']}"
                )
            # Persistent checkpoint: survives external 3-hour per-case timeout.
            checkpoint_rows = []
            for ec in model.EC:
                f = followers[ec]
                info = iteration_results[ec]
                for hour in model.T:
                    checkpoint_rows.append({
                        'Iteration': k, 'EC': ec, 'MV_Bus': self.EC_MV_BUS[ec],
                        'Hour': int(hour), 'Status': info['status'],
                        'FO_MV_HPR_EUR': HPR_obj, 'FO_EC_Phi_EUR': info['Phi'],
                        'Lambda_EUR_MWh': info['lambda'][hour],
                        'Y_neg': int(round(pyo.value(model.Y_Neg[ec,hour]))),
                        'Y_pos': int(round(pyo.value(model.Y_Pos[ec,hour]))),
                        'Flex_neg_kW': sum(pyo.value(f.fx_neg[a,hour])*f.sb*MW_TO_KW for a in f.A),
                        'Flex_pos_kW': sum(pyo.value(f.fx_pos[a,hour])*f.sb*MW_TO_KW for a in f.A),
                        'HPR_wall_time_s': HPR_wall_time,
                        'Follower_wall_time_s': info['Follower_wall_time'],
                    })
            pd.DataFrame(checkpoint_rows).to_excel('Checkpoint_Stage3_tmp.xlsx', index=False)
            os.replace('Checkpoint_Stage3_tmp.xlsx', 'Checkpoint_Stage3.xlsx')


            print(f"Iter {k:02d} | Cuts added={cuts_added} | Total cuts={len(model.new_cuts)}")

            if all_converged:
                print(f"All EC followers converged at iteration {k}.")
                return model,history

            if any_overshoot and cuts_added == 0:
                print('At least one EC reached MCC_OVERSHOOT and no violated follower cut remains to move the HPR solution.')
                return model,history

        print(f"Stopped after {MaxIterations} iterations without convergence.")
        return model,history

class ECInternalMarket:
    def __init__(self, Alpha_Beta=INTERNAL_MARKET_ALPHA_BETA):
        self.Alpha_Beta = Alpha_Beta

    def ReadBilevelResults(self,running,model,e):
        self.e = e
        self.block = model.LV[e]
        self.data = running.EC_Data[e]
        self.Time = len(list(self.block.T))
        self.Agents = list(self.block.A)
        self.Buses = list(self.block.B)
        self.sb = float(pyo.value(self.block.sb))
        self.Big_M = BIG_M

        asset_capacity = {i: pyo.value(self.block.DG[i]) + pyo.value(self.block.P_BT_max[i]) for i in self.Agents}
        total_asset = sum(asset_capacity.values())
        total_peak = sum(pyo.value(self.block.PL_Max[i]) for i in self.Agents)

        if total_asset > NUMERICAL_ZERO_TOL:
            beta_asset = {i: asset_capacity[i]/total_asset for i in self.Agents}
        else:
            beta_asset = {i: 0.0 for i in self.Agents}

        beta_load = {i: pyo.value(self.block.PL_Max[i])/total_peak for i in self.Agents}
        beta = {i: self.Alpha_Beta*beta_asset[i] + (1-self.Alpha_Beta)*beta_load[i] for i in self.Agents}
        beta_sum = sum(beta.values())
        self.Beta = {i: beta[i]/beta_sum for i in self.Agents}

        self.PG = {(i,t): pyo.value(self.block.pg[i,t]) for i in self.Agents for t in self.block.T}
        self.CH = {(i,t): pyo.value(self.block.ch[i,t]) for i in self.Agents for t in self.block.T}
        self.DS = {(i,t): pyo.value(self.block.ds[i,t]) for i in self.Agents for t in self.block.T}
        self.FX_NEG = {(i,t): pyo.value(self.block.fx_neg[i,t]) for i in self.Agents for t in self.block.T}
        self.FX_POS = {(i,t): pyo.value(self.block.fx_pos[i,t]) for i in self.Agents for t in self.block.T}
        self.DP = {(i,t): pyo.value(self.block.dp[i,t]) for i in self.Agents for t in self.block.T}
        self.LOSS_ALLOC = {(i,t): pyo.value(self.block.loss_alloc[i,t]) for i in self.Agents for t in self.block.T}
        self.PL = {(i,t): pyo.value(self.block.PL[i,t]) for i in self.Agents for t in self.block.T}
        self.KAPPA_BG = {(i,t): pyo.value(self.block.kappa_bg[i,t]) for i in self.Buses for t in self.block.T}
        self.KAPPA_SG = {(i,t): pyo.value(self.block.kappa_sg[i,t]) for i in self.Buses for t in self.block.T}
        self.LAMBDA_BG = {t: pyo.value(self.block.Lambda_BG[t]) for t in self.block.T}
        self.LAMBDA_SG = {t: pyo.value(self.block.Lambda_SG[t]) for t in self.block.T}

    def Model(self):
        model = pyo.ConcreteModel()

        ## SETS ##
        model.A = pyo.Set(initialize=self.Agents)
        model.B = pyo.Set(initialize=self.Buses)
        model.T = pyo.Set(initialize=np.arange(1,self.Time+1))

        ## PARAMETERS ##
        model.sb = self.sb
        model.Big_M = self.Big_M
        model.Alpha_Beta = self.Alpha_Beta
        model.Beta = pyo.Param(model.A,initialize=self.Beta)
        model.PG = pyo.Param(model.A,model.T,initialize=self.PG)
        model.CH = pyo.Param(model.A,model.T,initialize=self.CH)
        model.DS = pyo.Param(model.A,model.T,initialize=self.DS)
        model.FX_NEG = pyo.Param(model.A,model.T,initialize=self.FX_NEG)
        model.FX_POS = pyo.Param(model.A,model.T,initialize=self.FX_POS)
        model.DP = pyo.Param(model.A,model.T,initialize=self.DP)
        model.LOSS_ALLOC = pyo.Param(model.A,model.T,initialize=self.LOSS_ALLOC)
        model.PL = pyo.Param(model.A,model.T,initialize=self.PL)
        model.KAPPA_BG = pyo.Param(model.B,model.T,initialize=self.KAPPA_BG)
        model.KAPPA_SG = pyo.Param(model.B,model.T,initialize=self.KAPPA_SG)
        model.Lambda_BG = pyo.Param(model.T,initialize=self.LAMBDA_BG)
        model.Lambda_SG = pyo.Param(model.T,initialize=self.LAMBDA_SG)

        ## VARIABLES ##
        model.dp_mk = pyo.Var(model.A,model.T,within=pyo.Reals,initialize=0)
        model.dp_pos = pyo.Var(model.A,model.T,within=pyo.NonNegativeReals,initialize=0)
        model.dp_neg = pyo.Var(model.A,model.T,within=pyo.NonNegativeReals,initialize=0)
        model.p_bg = pyo.Var(model.A,model.T,within=pyo.NonNegativeReals,initialize=0)
        model.p_sg = pyo.Var(model.A,model.T,within=pyo.NonNegativeReals,initialize=0)
        model.p_sm = pyo.Var(model.A,model.T,within=pyo.NonNegativeReals,initialize=0)
        model.p_bm = pyo.Var(model.A,model.T,within=pyo.NonNegativeReals,initialize=0)
        model.y = pyo.Var(model.A,model.T,within=pyo.Binary,initialize=0)

        ## OBJECTIVE FUNCTION ##
        def Fun_obj(model):
            return sum(model.Lambda_BG[t]*model.p_bg[i,t]*model.sb - model.Lambda_SG[t]*model.p_sg[i,t]*model.sb for i in model.A for t in model.T)
        model.FunObj = pyo.Objective(rule=Fun_obj,sense=pyo.minimize)

        ## CONSTRAINTS ##
        ## Internal Market --------------------------------------------->
        def Market_DeltaP(model,i,t):
            collective_generation = sum(model.PG[j,t] + model.DS[j,t] for j in model.A)
            return model.dp_mk[i,t] == model.Beta[i]*collective_generation - (model.PL[i,t]/model.sb) - model.CH[i,t] + model.FX_NEG[i,t] - model.FX_POS[i,t]
        model.market_delta_p = pyo.Constraint(model.A,model.T,rule=Market_DeltaP)

        def Market_Constraint_1(model,i,t):
            return model.dp_pos[i,t] == model.p_sg[i,t] + model.p_sm[i,t]
        model.market_constraint_1 = pyo.Constraint(model.A,model.T,rule=Market_Constraint_1)

        def Market_Constraint_2(model,i,t):
            return model.dp_neg[i,t] == model.p_bg[i,t] + model.p_bm[i,t]
        model.market_constraint_2 = pyo.Constraint(model.A,model.T,rule=Market_Constraint_2)

        def Market_Constraint_3(model,i,t):
            return model.dp_mk[i,t] == model.dp_pos[i,t] - model.dp_neg[i,t] + model.LOSS_ALLOC[i,t]
        model.market_constraint_3 = pyo.Constraint(model.A,model.T,rule=Market_Constraint_3)

        def Market_Constraint_4(model,i,t):
            return model.dp_pos[i,t] <= model.Big_M*model.y[i,t]
        model.market_constraint_4 = pyo.Constraint(model.A,model.T,rule=Market_Constraint_4)

        def Market_Constraint_5(model,i,t):
            return model.dp_neg[i,t] <= model.Big_M*(1-model.y[i,t])
        model.market_constraint_5 = pyo.Constraint(model.A,model.T,rule=Market_Constraint_5)

        def Market_Constraint_7(model,t):
            return sum(model.p_sg[i,t] for i in model.A) == sum(model.KAPPA_SG[i,t] for i in model.B)
        model.market_constraint_7 = pyo.Constraint(model.T,rule=Market_Constraint_7)

        def Market_Constraint_8(model,t):
            return sum(model.p_bg[i,t] for i in model.A) == sum(model.KAPPA_BG[i,t] for i in model.B)
        model.market_constraint_8 = pyo.Constraint(model.T,rule=Market_Constraint_8)

        def Market_Constraint_9(model,t):
            return sum(model.p_sm[i,t] for i in model.A) == sum(model.p_bm[i,t] for i in model.A)
        model.market_constraint_9 = pyo.Constraint(model.T,rule=Market_Constraint_9)

        return model

    def Solver(self,model):
        self.opt = pyo.SolverFactory(SOLVER_NAME)
        results = self.opt.solve(model)
        return results

    def Export_Results(self,model,results,FileName='Results_EC_Internal_Market.xlsx'):
        def _safe_value(x):
            v = pyo.value(x,exception=False)
            return np.nan if v is None else float(v)

        def _bus_time_df(component,buses,times,scale=1.0,unit='kW'):
            rows = []
            for i in buses:
                row = {'Bus': int(i)}
                for t in times:
                    row[f't={int(t)} [{unit}]'] = _safe_value(component[i,t])*scale
                rows.append(row)
            return pd.DataFrame(rows)

        summary = pd.DataFrame([{
            'Objective [EUR]': _safe_value(model.FunObj),
            'Solver_Status': str(results.solver.status),
            'Termination_Condition': str(results.solver.termination_condition),
            'Wall_Time [s]': float(getattr(results.solver,'wall_time',0.0) or 0.0),
            'Alpha_Beta [-]': model.Alpha_Beta,
            'Total_BG [kWh]': sum(_safe_value(model.p_bg[i,t])*model.sb*MW_TO_KW for i in model.A for t in model.T),
            'Total_SG [kWh]': sum(_safe_value(model.p_sg[i,t])*model.sb*MW_TO_KW for i in model.A for t in model.T),
            'Total_Local_Buy [kWh]': sum(_safe_value(model.p_bm[i,t])*model.sb*MW_TO_KW for i in model.A for t in model.T),
            'Total_Local_Sell [kWh]': sum(_safe_value(model.p_sm[i,t])*model.sb*MW_TO_KW for i in model.A for t in model.T)
        }])

        EC = {}
        EC['EC_Beta'] = pd.DataFrame([{'Bus': int(i),'Beta [-]': _safe_value(model.Beta[i])} for i in model.A])
        EC['EC_PG_Fixed_kW'] = _bus_time_df(model.PG,model.A,model.T,model.sb*MW_TO_KW,'kW')
        EC['EC_CH_Fixed_kW'] = _bus_time_df(model.CH,model.A,model.T,model.sb*MW_TO_KW,'kW')
        EC['EC_DS_Fixed_kW'] = _bus_time_df(model.DS,model.A,model.T,model.sb*MW_TO_KW,'kW')
        EC['EC_Fx_Neg_Fixed_kW'] = _bus_time_df(model.FX_NEG,model.A,model.T,model.sb*MW_TO_KW,'kW')
        EC['EC_Fx_Pos_Fixed_kW'] = _bus_time_df(model.FX_POS,model.A,model.T,model.sb*MW_TO_KW,'kW')
        EC['EC_DP_Physical_kW'] = _bus_time_df(model.DP,model.A,model.T,model.sb*MW_TO_KW,'kW')
        EC['EC_Loss_Alloc_kW'] = _bus_time_df(model.LOSS_ALLOC,model.A,model.T,model.sb*MW_TO_KW,'kW')
        EC['EC_DP_Market_kW'] = _bus_time_df(model.dp_mk,model.A,model.T,model.sb*MW_TO_KW,'kW')
        EC['EC_DP_Pos_kW'] = _bus_time_df(model.dp_pos,model.A,model.T,model.sb*MW_TO_KW,'kW')
        EC['EC_DP_Neg_kW'] = _bus_time_df(model.dp_neg,model.A,model.T,model.sb*MW_TO_KW,'kW')
        EC['EC_P_BG_kW'] = _bus_time_df(model.p_bg,model.A,model.T,model.sb*MW_TO_KW,'kW')
        EC['EC_P_SG_kW'] = _bus_time_df(model.p_sg,model.A,model.T,model.sb*MW_TO_KW,'kW')
        EC['EC_P_BM_kW'] = _bus_time_df(model.p_bm,model.A,model.T,model.sb*MW_TO_KW,'kW')
        EC['EC_P_SM_kW'] = _bus_time_df(model.p_sm,model.A,model.T,model.sb*MW_TO_KW,'kW')
        EC['EC_y'] = _bus_time_df(model.y,model.A,model.T,1.0,'-')

        pool_rows = []
        for t in model.T:
            pool_generation = sum(_safe_value(model.PG[i,t]) + _safe_value(model.DS[i,t]) for i in model.A)*model.sb*MW_TO_KW
            kappa_bg = sum(_safe_value(model.KAPPA_BG[i,t]) for i in model.B)*model.sb*MW_TO_KW
            kappa_sg = sum(_safe_value(model.KAPPA_SG[i,t]) for i in model.B)*model.sb*MW_TO_KW
            p_bg = sum(_safe_value(model.p_bg[i,t]) for i in model.A)*model.sb*MW_TO_KW
            p_sg = sum(_safe_value(model.p_sg[i,t]) for i in model.A)*model.sb*MW_TO_KW
            p_bm = sum(_safe_value(model.p_bm[i,t]) for i in model.A)*model.sb*MW_TO_KW
            p_sm = sum(_safe_value(model.p_sm[i,t]) for i in model.A)*model.sb*MW_TO_KW
            pool_rows.append({
                'Hour': int(t),
                'Collective_PV_plus_DS [kW]': pool_generation,
                'Stage3_Kappa_BG [kW]': kappa_bg,
                'Stage4_P_BG [kW]': p_bg,
                'BG_Difference [kW]': p_bg-kappa_bg,
                'Stage3_Kappa_SG [kW]': kappa_sg,
                'Stage4_P_SG [kW]': p_sg,
                'SG_Difference [kW]': p_sg-kappa_sg,
                'Local_Buy [kW]': p_bm,
                'Local_Sell [kW]': p_sm,
                'Local_Difference [kW]': p_sm-p_bm
            })
        EC['EC_Market_Check'] = pd.DataFrame(pool_rows)

        with pd.ExcelWriter(FileName,engine='openpyxl') as writer:
            summary.to_excel(writer,sheet_name='Summary',index=False)
            for name,df in EC.items():
                df.to_excel(writer,sheet_name=name[:31],index=False)

            for ws in writer.book.worksheets:
                ws.freeze_panes = 'B2'
                ws.auto_filter.ref = ws.dimensions
                for cell in ws[1]:
                    font = copy(cell.font)
                    font.bold = True
                    cell.font = font
                ws.column_dimensions['A'].width = 18
                if ws.max_column >= 2:
                    ws.column_dimensions['B'].width = 14
                if ws.max_column >= 3:
                    ws.column_dimensions['C'].width = 14
                for col_idx in range(4,ws.max_column+1):
                    from openpyxl.utils import get_column_letter
                    ws.column_dimensions[get_column_letter(col_idx)].width = 13

        print(f'Results exported to {FileName}')

if __name__ == '__main__':
    ## STAGE 1: EC BASELINES ##
    ec_models = {}
    EC_Kappa_BG = {}
    EC_Kappa_SG = {}

    for e,EC_FILE in EC_FILES.items():
        ec_running = EnergyCommunity()
        ec_running.ReadExcelFile(EC_FILE)
        ec_model = ec_running.Model()
        ec_results = ec_running.Solver(ec_model)

        print(f'{e}:',ec_results.solver.status,ec_results.solver.termination_condition)
        if ec_results.solver.termination_condition not in [pyo.TerminationCondition.optimal,pyo.TerminationCondition.feasible]:
            raise RuntimeError(f'{e} baseline at MV bus {EC_MV_BUS[e]} was not solved correctly.')

        print(f'{e} at MV bus {EC_MV_BUS[e]} objective:',pyo.value(ec_model.FunObj))
        ec_running.Export_Results(ec_model,ec_results,FileName=f'Results_{e}_Baseline.xlsx')
        ec_models[e] = ec_model

        for t in ec_model.T:
            EC_Kappa_BG[e,t] = sum(pyo.value(ec_model.kappa_bg[i,t])*ec_model.sb for i in ec_model.B)
            EC_Kappa_SG[e,t] = sum(pyo.value(ec_model.kappa_sg[i,t])*ec_model.sb for i in ec_model.B)

    ## STAGE 2: MV ACTIVATION ##
    mv_running = MediumVoltage()
    mv_running.ReadExcelFile(MV_CASE_STUDY_FILE,EC_FILES,EC_Kappa_BG,EC_Kappa_SG)
    mv_model = mv_running.Model()
    mv_results = mv_running.Solver(mv_model)

    print('MV:',mv_results.solver.status,mv_results.solver.termination_condition)
    if mv_results.solver.termination_condition not in [pyo.TerminationCondition.optimal,pyo.TerminationCondition.feasible]:
        raise RuntimeError('MV activation problem was not solved correctly.')

    print('MV objective:',pyo.value(mv_model.FunObj))
    mv_running.Export_Results(mv_model,mv_results,FileName='Results_MV_Activation.xlsx')

    Y_Neg = {(e,t): int(round(pyo.value(mv_model.y_neg_ec[e,t]))) for e in mv_model.EC for t in mv_model.T}
    Y_Pos = {(e,t): int(round(pyo.value(mv_model.y_pos_ec[e,t]))) for e in mv_model.EC for t in mv_model.T}

    print('Fixed activation pattern passed to bilevel:')
    for e in mv_model.EC:
        for t in mv_model.T:
            if Y_Neg[e,t] == 1 or Y_Pos[e,t] == 1:
                print(f'{e} bus {mv_running.EC_MV_BUS[e]} | t={t} | Y_neg={Y_Neg[e,t]} | Y_pos={Y_Pos[e,t]}')

    ## STAGE 3: BILEVEL COORDINATION ##
    running = HighPointRelaxation()
    running.ReadExcelFile(MV_CASE_STUDY_FILE,EC_FILES,Y_Neg,Y_Pos)
    model = running.Model()
    followers = {e: running.Follower_Model(e) for e in running.EC}

    model,history = running.Algorithm(model,followers)
    running.Export_Results(model,followers,history,FileName=f'Results_Bilevel_Coordination_McCk_PW{MCCORMICK_LAMBDA_SEGMENTS}.xlsx')
    running.Export_Final_Summary(model,followers,FileName=f'Results_Final_Summary_Bilevel_McCk_PW{MCCORMICK_LAMBDA_SEGMENTS}.xlsx')
