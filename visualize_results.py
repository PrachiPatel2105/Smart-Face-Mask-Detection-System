"""
Visualization Script for Detection Results
Bonus feature using Matplotlib
"""

import pandas as pd
import matplotlib.pyplot as plt
from datetime import datetime
import os

def visualize_results(log_file='attendance_log.csv'):
    """Generate graphical reports from detection logs"""
    
    if not os.path.exists(log_file):
        print("No log file found. Run the detection system first.")
        return
    
    df = pd.read_csv(log_file)
    
    if df.empty:
        print("No data in log file.")
        return
    
    # Create figure with subplots
    fig = plt.figure(figsize=(15, 10))
    fig.suptitle('Face Mask Detection Analysis Report', fontsize=16, fontweight='bold')
    
    # 1. Mask Status Distribution (Pie Chart)
    ax1 = plt.subplot(2, 3, 1)
    mask_counts = df['MaskStatus'].value_counts()
    colors = ['#27ae60', '#e74c3c']
    ax1.pie(mask_counts.values, labels=mask_counts.index, autopct='%1.1f%%',
            colors=colors, startangle=90)
    ax1.set_title('Mask Status Distribution')
    
    # 2. Detections Over Time (Line Chart)
    ax2 = plt.subplot(2, 3, 2)
    df['DateTime'] = pd.to_datetime(df['Date'] + ' ' + df['Time'])
    df_sorted = df.sort_values('DateTime')
    
    # Count detections per minute
    df_sorted['Minute'] = df_sorted['DateTime'].dt.floor('T')
    detections_per_minute = df_sorted.groupby('Minute').size()
    
    ax2.plot(range(len(detections_per_minute)), detections_per_minute.values, 
             marker='o', color='#3498db', linewidth=2)
    ax2.set_title('Detections Over Time')
    ax2.set_xlabel('Time Interval')
    ax2.set_ylabel('Number of Detections')
    ax2.grid(True, alpha=0.3)
    
    # 3. Mask Status by Person (Bar Chart)
    ax3 = plt.subplot(2, 3, 3)
    person_mask_status = df.groupby(['PersonID', 'MaskStatus']).size().unstack(fill_value=0)
    
    if len(person_mask_status) > 10:
        person_mask_status = person_mask_status.head(10)
    
    person_mask_status.plot(kind='bar', ax=ax3, color=['#27ae60', '#e74c3c'])
    ax3.set_title('Mask Status by Person (Top 10)')
    ax3.set_xlabel('Person ID')
    ax3.set_ylabel('Count')
    ax3.legend(title='Status')
    ax3.tick_params(axis='x', rotation=45)
    
    # 4. Hourly Detection Pattern (Bar Chart)
    ax4 = plt.subplot(2, 3, 4)
    df['Hour'] = pd.to_datetime(df['Time']).dt.hour
    hourly_counts = df.groupby('Hour').size()
    
    ax4.bar(hourly_counts.index, hourly_counts.values, color='#9b59b6')
    ax4.set_title('Detections by Hour')
    ax4.set_xlabel('Hour of Day')
    ax4.set_ylabel('Number of Detections')
    ax4.grid(True, alpha=0.3, axis='y')
    
    # 5. Compliance Rate (Gauge-style)
    ax5 = plt.subplot(2, 3, 5)
    total = len(df)
    masked = len(df[df['MaskStatus'] == 'Mask'])
    compliance_rate = (masked / total) * 100
    
    # Create a simple bar to show compliance
    ax5.barh(['Compliance'], [compliance_rate], color='#27ae60', height=0.5)
    ax5.barh(['Compliance'], [100-compliance_rate], left=[compliance_rate], 
             color='#e74c3c', height=0.5)
    ax5.set_xlim(0, 100)
    ax5.set_title(f'Mask Compliance Rate: {compliance_rate:.1f}%')
    ax5.set_xlabel('Percentage')
    
    # 6. Summary Statistics (Text)
    ax6 = plt.subplot(2, 3, 6)
    ax6.axis('off')
    
    summary_text = f"""
    SUMMARY STATISTICS
    {'='*40}
    
    Total Detections: {len(df)}
    Unique People: {df['PersonID'].nunique()}
    
    With Mask: {masked} ({compliance_rate:.1f}%)
    Without Mask: {total - masked} ({100-compliance_rate:.1f}%)
    
    Date Range:
    From: {df['Date'].min()}
    To: {df['Date'].max()}
    
    Most Active Hour: {hourly_counts.idxmax()}:00
    Peak Detections: {hourly_counts.max()}
    """
    
    ax6.text(0.1, 0.5, summary_text, fontsize=11, family='monospace',
             verticalalignment='center')
    
    plt.tight_layout()
    
    # Save figure
    output_file = 'detection_analysis.png'
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"Analysis saved to {output_file}")
    
    plt.show()

def print_detailed_report(log_file='attendance_log.csv'):
    """Print detailed text report"""
    
    if not os.path.exists(log_file):
        print("No log file found.")
        return
    
    df = pd.read_csv(log_file)
    
    if df.empty:
        print("No data available.")
        return
    
    print("\n" + "="*60)
    print("DETAILED DETECTION REPORT")
    print("="*60)
    
    # Overall statistics
    print("\nOVERALL STATISTICS:")
    print(f"  Total Detections: {len(df)}")
    print(f"  Unique People: {df['PersonID'].nunique()}")
    print(f"  Date Range: {df['Date'].min()} to {df['Date'].max()}")
    
    # Mask status breakdown
    print("\nMASK STATUS BREAKDOWN:")
    mask_counts = df['MaskStatus'].value_counts()
    for status, count in mask_counts.items():
        percentage = (count / len(df)) * 100
        print(f"  {status}: {count} ({percentage:.1f}%)")
    
    # Per person analysis
    print("\nPER PERSON ANALYSIS:")
    person_stats = df.groupby('PersonID').agg({
        'MaskStatus': lambda x: f"Mask: {sum(x=='Mask')}, No Mask: {sum(x=='No Mask')}"
    })
    print(person_stats.to_string())
    
    # Hourly pattern
    print("\nHOURLY DETECTION PATTERN:")
    df['Hour'] = pd.to_datetime(df['Time']).dt.hour
    hourly = df.groupby('Hour').size()
    for hour, count in hourly.items():
        print(f"  {hour:02d}:00 - {count} detections")
    
    print("\n" + "="*60)

if __name__ == '__main__':
    print("Generating visualization...")
    visualize_results()
    print("\nGenerating detailed report...")
    print_detailed_report()
