import "./globals.css";

export const metadata = {
  title: "Fantasy Basketball Projections",
  description: "Fantasy basketball forecasts for Sleeper leagues.",
};

export default function RootLayout({ children }) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
