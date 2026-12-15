using System;
using System.Drawing;
using System.Windows.Forms;

internal static class Feedback
{
    [STAThread]
    private static int Main(string[] args)
    {
        Application.EnableVisualStyles();
        Application.SetCompatibleTextRenderingDefault(false);
#if BOOK
        const string action = "翻开书本";
        const string detail = "合上书再翻开，可再次触发。";
        Color accent = Color.FromArgb(128, 218, 199);
#else
        const string action = "竖起大拇指";
        const string detail = "放下手再竖起拇指，可再次触发。";
        Color accent = Color.FromArgb(255, 201, 117);
#endif
        using (Form view = new Form())
        {
            view.Text = "Teachable Reality · " + action;
            view.StartPosition = FormStartPosition.Manual;
            view.ClientSize = new Size(372, 180);
            // Keep the video on the left clear during live control.
            view.Load += (sender, e) => {
                Rectangle area = Screen.FromPoint(Cursor.Position).WorkingArea;
                view.Location = new Point(Math.Max(area.Left, area.Right - view.Width - 16),
                                          Math.Max(area.Top, area.Bottom - view.Height - 16));
            };
            view.FormBorderStyle = FormBorderStyle.FixedDialog;
            view.MaximizeBox = false;
            view.BackColor = Color.FromArgb(20, 39, 56);
            view.Controls.Add(Line("已触发    " + DateTime.Now.ToString("HH:mm:ss"), 16, 11, accent));
            view.Controls.Add(Line(action, 47, 23, Color.White));
            view.Controls.Add(Line(detail, 104, 12, Color.WhiteSmoke));
            view.Controls.Add(Line("按 Esc 关闭本窗口", 142, 10, Color.LightGray));
            view.KeyPreview = true;
            view.KeyDown += (sender, e) => { if (e.KeyCode == Keys.Escape) view.Close(); };
            if (args.Length == 1 && args[0] == "--check")
                return view.Handle != IntPtr.Zero && view.Controls.Count == 4 ? 0 : 1;
            Application.Run(view);
        }
        return 0;
    }

    private static Label Line(string text, int top, int size, Color color)
    {
        return new Label {
            AutoSize = true, Left = 22, Top = top, Text = text, ForeColor = color,
            Font = new Font("Microsoft YaHei UI", size)
        };
    }
}
