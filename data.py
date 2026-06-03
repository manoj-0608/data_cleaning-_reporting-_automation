# ============================================================
# STEP 1: IMPORT LIBRARIES
# ============================================================
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# ============================================================
# STEP 2: LOAD THE DATASET
# ============================================================
df = pd.read_csv('employee_data_raw.csv')

print("✅ Dataset Loaded Successfully!")
print(f"   Rows    : {df.shape[0]}")
print(f"   Columns : {df.shape[1]}")
print()
print("📋 First 5 rows:")
print(df.head())
print()
print("❌ Missing Values per Column:")
print(df.isnull().sum())
print()
print(f"❌ Duplicate Rows: {df.duplicated().sum()}")
print()
print("📋 Unique values in Department:", df['Department'].unique())
print("📋 Unique values in Gender    :", df['Gender'].unique())

# ============================================================
# STEP 3: DATA CLEANING
# ============================================================

# --- 3.1 Remove Duplicate Rows ---
before = len(df)
df.drop_duplicates(inplace=True)
df.reset_index(drop=True, inplace=True)
print(f"✅ Duplicates removed: {before - len(df)} rows")
print(f"   Rows remaining: {len(df)}")

# --- 3.2 Fix Department Names ---
# 'sales', 'SALES', 'Sales' → all become 'Sales'
df['Department'] = df['Department'].str.strip().str.title()
df['Department'] = df['Department'].replace({'It': 'IT', 'Hr': 'HR'})
print(f"\n✅ Department fixed:")
print(df['Department'].value_counts())

# --- 3.3 Fix Gender Values ---
# 'male', 'M', 'Female', 'f' → all standardized
def clean_gender(x):
    if pd.isnull(x): return 'Unknown'
    x = str(x).strip().lower()
    if x in ['male', 'm']:   return 'Male'
    if x in ['female', 'f']: return 'Female'
    return 'Unknown'

df['Gender'] = df['Gender'].apply(clean_gender)
print(f"\n✅ Gender fixed:")
print(df['Gender'].value_counts())

# --- 3.4 Fix Age — Remove Invalid Values, Fill with Median ---
# Remove ages like -5 and 999 (not realistic)
df['Age'] = pd.to_numeric(df['Age'], errors='coerce')
df.loc[(df['Age'] < 18) | (df['Age'] > 80), 'Age'] = np.nan
df['Age'] = df['Age'].fillna(df['Age'].median()).round().astype(int)
print(f"✅ Age fixed:")
print(f"   Range : {df['Age'].min()} - {df['Age'].max()}")
print(f"   Mean  : {df['Age'].mean():.1f}")

# --- 3.5 Fix Performance Score — Remove Out of Range Values ---
# Valid range is only 1 to 10
df['Performance_Score'] = pd.to_numeric(df['Performance_Score'], errors='coerce')
df.loc[(df['Performance_Score'] < 1) | (df['Performance_Score'] > 10), 'Performance_Score'] = np.nan
df['Performance_Score'] = df['Performance_Score'].fillna(df['Performance_Score'].median())
print(f"\n✅ Performance Score fixed:")
print(f"   Range : {df['Performance_Score'].min()} - {df['Performance_Score'].max()}")

# --- 3.6 Fix Projects Completed — Remove Negative Values ---
df['Projects_Completed'] = pd.to_numeric(df['Projects_Completed'], errors='coerce')
df.loc[df['Projects_Completed'] < 0, 'Projects_Completed'] = np.nan
df['Projects_Completed'] = df['Projects_Completed'].fillna(df['Projects_Completed'].median()).round().astype(int)
print(f"\n✅ Projects Completed fixed:")
print(f"   Range : {df['Projects_Completed'].min()} - {df['Projects_Completed'].max()}")

# --- 3.7 Fix Salary — Fill Missing with Department Median ---
# Using department median is smarter than global median
df['Salary'] = pd.to_numeric(df['Salary'], errors='coerce')
df['Salary'] = df.groupby('Department')['Salary'].transform(lambda x: x.fillna(x.median()))
df['Salary'] = df['Salary'].round(2)
print(f"\n✅ Salary fixed:")
print(f"   Range : ${df['Salary'].min():,.0f} - ${df['Salary'].max():,.0f}")
print(f"   Mean  : ${df['Salary'].mean():,.0f}")

# --- 3.8 Fill Remaining Numeric Columns with Median ---
for col in ['Satisfaction_Rating', 'Training_Hours', 'Bonus_Pct']:
    df[col] = df[col].fillna(df[col].median())
    print(f"✅ {col} fixed — Mean: {df[col].mean():.2f}")

# --- 3.9 Fill Region with Mode (most frequent value) ---
df['Region'] = df['Region'].fillna(df['Region'].mode()[0])
print(f"\n✅ Region fixed:")
print(df['Region'].value_counts())

# --- 3.10 Fix Join Date & Create Years Employed Column ---
df['Join_Date'] = pd.to_datetime(df['Join_Date'], errors='coerce')
df['Join_Date'] = df['Join_Date'].fillna(pd.Timestamp('2020-01-01'))
df['Years_Employed'] = ((pd.Timestamp.now() - df['Join_Date']).dt.days / 365).round(1)
print(f"\n✅ Join Date fixed")
print(f"   Years Employed Range: {df['Years_Employed'].min()} - {df['Years_Employed'].max()}")

# --- 3.11 Fill Missing Emails ---
df['Email'] = df['Email'].fillna('unknown@company.com')
print(f"\n✅ Email fixed — Nulls remaining: {df['Email'].isnull().sum()}")

# --- 3.12 Create New Feature Columns ---
df['Salary_Band'] = pd.cut(df['Salary'],
                            bins=[0, 35000, 55000, 75000, 999999],
                            labels=['Low', 'Mid', 'High', 'Executive'])

df['Performance_Category'] = pd.cut(df['Performance_Score'],
                                     bins=[0, 3, 6, 8, 10],
                                     labels=['Poor', 'Average', 'Good', 'Excellent'])

print(f"\n✅ New columns created: Salary_Band, Performance_Category")

# --- Final Check ---
print(f"\n📋 FINAL NULL CHECK:")
print(df.isnull().sum())
print(f"\n✅ Final cleaned shape: {df.shape}")

# --- Save Cleaned Dataset ---
df.to_csv('employee_data_cleaned.csv', index=False)
print("\n✅ Cleaned file saved: employee_data_cleaned.csv")

# ============================================================
# STEP 4: AUTOMATED VISUAL REPORT (10 CHARTS)
# ============================================================
print("\n📊 Generating Visual Report...")

plt.style.use('seaborn-v0_8-whitegrid')
fig = plt.figure(figsize=(20, 24))
fig.suptitle('Employee Data — Automated Cleaning & Analytics Report',
             fontsize=22, fontweight='bold', y=0.98, color='#2C2C2A')
gs = gridspec.GridSpec(4, 3, figure=fig, hspace=0.45, wspace=0.35)
colors = ['#1D9E75', '#378ADD', '#D85A30', '#BA7517', '#D4537E', '#7F77DD']

# Chart 1: Department Headcount
ax1 = fig.add_subplot(gs[0, 0])
dept_counts = df['Department'].value_counts()
bars = ax1.bar(dept_counts.index, dept_counts.values, color=colors[:len(dept_counts)], edgecolor='white')
ax1.set_title('Headcount by Department', fontweight='bold', fontsize=13)
ax1.set_xlabel('Department'); ax1.set_ylabel('Count')
ax1.tick_params(axis='x', rotation=30)
for bar in bars:
    ax1.text(bar.get_x()+bar.get_width()/2, bar.get_height()+3,
             str(int(bar.get_height())), ha='center', fontsize=9)

# Chart 2: Salary Distribution
ax2 = fig.add_subplot(gs[0, 1])
ax2.hist(df['Salary'], bins=30, color='#1D9E75', edgecolor='white', alpha=0.85)
ax2.axvline(df['Salary'].mean(), color='#D85A30', linestyle='--', linewidth=2,
            label=f"Mean: ${df['Salary'].mean():,.0f}")
ax2.set_title('Salary Distribution', fontweight='bold', fontsize=13)
ax2.set_xlabel('Salary ($)'); ax2.set_ylabel('Frequency')
ax2.legend(fontsize=9)

# Chart 3: Gender Pie
ax3 = fig.add_subplot(gs[0, 2])
gc = df['Gender'].value_counts()
ax3.pie(gc, labels=gc.index, autopct='%1.1f%%',
        colors=['#378ADD','#D4537E','#B4B2A9'], startangle=90)
ax3.set_title('Gender Distribution', fontweight='bold', fontsize=13)

# Chart 4: Avg Salary by Department
ax4 = fig.add_subplot(gs[1, 0])
avg_sal = df.groupby('Department')['Salary'].mean().sort_values()
bars = ax4.barh(avg_sal.index, avg_sal.values, color='#378ADD', alpha=0.85)
ax4.set_title('Avg Salary by Department', fontweight='bold', fontsize=13)
ax4.set_xlabel('Avg Salary ($)')
for bar in bars:
    ax4.text(bar.get_width()+300, bar.get_y()+bar.get_height()/2,
             f"${bar.get_width():,.0f}", va='center', fontsize=9)

# Chart 5: Performance Categories
ax5 = fig.add_subplot(gs[1, 1])
pc = df['Performance_Category'].value_counts().reindex(['Poor','Average','Good','Excellent'])
bars = ax5.bar(pc.index, pc.values,
               color=['#E24B4A','#EF9F27','#1D9E75','#0F6E56'], edgecolor='white')
ax5.set_title('Performance Categories', fontweight='bold', fontsize=13)
ax5.set_xlabel('Category'); ax5.set_ylabel('Count')
for bar in bars:
    ax5.text(bar.get_x()+bar.get_width()/2, bar.get_height()+3,
             str(int(bar.get_height())), ha='center', fontsize=9)

# Chart 6: Region Distribution
ax6 = fig.add_subplot(gs[1, 2])
rc = df['Region'].value_counts()
ax6.bar(rc.index, rc.values, color=colors, edgecolor='white')
ax6.set_title('Headcount by Region', fontweight='bold', fontsize=13)
ax6.set_xlabel('Region'); ax6.set_ylabel('Count')

# Chart 7: Salary vs Performance Scatter
ax7 = fig.add_subplot(gs[2, 0:2])
cat_colors = {'Poor':'#E24B4A','Average':'#EF9F27','Good':'#1D9E75','Excellent':'#0F6E56'}
for cat, color in cat_colors.items():
    mask = df['Performance_Category'] == cat
    ax7.scatter(df.loc[mask,'Performance_Score'], df.loc[mask,'Salary'],
                c=color, label=cat, alpha=0.5, s=18)
ax7.set_title('Salary vs Performance Score', fontweight='bold', fontsize=13)
ax7.set_xlabel('Performance Score'); ax7.set_ylabel('Salary ($)')
ax7.legend(title='Performance', fontsize=9)

# Chart 8: Years Employed
ax8 = fig.add_subplot(gs[2, 2])
ax8.hist(df['Years_Employed'], bins=10, color='#7F77DD', edgecolor='white', alpha=0.85)
ax8.set_title('Years Employed Distribution', fontweight='bold', fontsize=13)
ax8.set_xlabel('Years'); ax8.set_ylabel('Count')

# Chart 9: Correlation Heatmap
ax9 = fig.add_subplot(gs[3, 0:2])
num_cols = ['Age','Salary','Performance_Score','Projects_Completed',
            'Satisfaction_Rating','Training_Hours','Bonus_Pct','Years_Employed']
corr = df[num_cols].corr()
sns.heatmap(corr, ax=ax9, annot=True, fmt='.2f', cmap='coolwarm', center=0,
            linewidths=0.5, annot_kws={'size':8}, square=True)
ax9.set_title('Correlation Heatmap', fontweight='bold', fontsize=13)
ax9.tick_params(axis='x', rotation=30)

# Chart 10: Salary Band Pie
ax10 = fig.add_subplot(gs[3, 2])
sb = df['Salary_Band'].value_counts().reindex(['Low','Mid','High','Executive'])
ax10.pie(sb, labels=sb.index, autopct='%1.1f%%',
         colors=['#F7C1C1','#B5D4F4','#9FE1CB','#5DCAA5'], startangle=90)
ax10.set_title('Salary Band Breakdown', fontweight='bold', fontsize=13)

plt.savefig('report.png', dpi=150, bbox_inches='tight', facecolor='white')
plt.show()
print("✅ Report saved as report.png")


# ============================================================
# STEP 5: SUMMARY STATISTICS REPORT
# ============================================================
print("\n" + "=" * 50)
print("        FINAL PROJECT SUMMARY REPORT")
print("=" * 50)
print(f"  Total Employees        : {len(df)}")
print(f"  Total Columns          : {df.shape[1]}")
print(f"  Departments            : {df['Department'].nunique()}")
print(f"  Regions                : {df['Region'].nunique()}")
print(f"  Avg Age                : {df['Age'].mean():.1f} years")
print(f"  Avg Salary             : ${df['Salary'].mean():,.2f}")
print(f"  Avg Performance Score  : {df['Performance_Score'].mean():.2f} / 10")
print(f"  Avg Satisfaction       : {df['Satisfaction_Rating'].mean():.2f} / 5")
print(f"  Avg Projects Completed : {df['Projects_Completed'].mean():.1f}")
print(f"  Avg Training Hours     : {df['Training_Hours'].mean():.1f} hrs")
print("=" * 50)

print("\n📋 Top 5 Highest Paid Employees:")
top5 = df[['Name','Department','Salary']].sort_values('Salary', ascending=False).head()
print(top5.to_string(index=False))

print("\n📋 Avg Salary by Department:")
print(df.groupby('Department')['Salary'].mean().round(2).to_string())

print("\n📋 Performance Category Breakdown:")
print(df['Performance_Category'].value_counts().to_string())

print("\n✅ PROJECT COMPLETE!")
print("   Files saved in your project folder:")
print("   📄 employee_data_raw.csv")
print("   📄 employee_data_cleaned.csv")
print("   📊 report.png")